//! Other versions of the same shot, found next to a Read's file: sibling version folders
//! (`.../RENDER/v05/...` beside `.../RENDER/v06/...`) and version tokens in file names
//! (`_v05`). Read-only listing of the disk; used by "Compare with…" and by version up / down /
//! latest on Read and Write nodes (`read_step`, `write_step`).
//!
//! Also the other path moves of the node graph: the next or previous camera of a path
//! (`cam01` → `cam02`, `camA` → `camB`, `camera_step`), plain text search and replace in paths
//! (`replace_text`) and the tiles of a UDIM texture set (`udim_tiles`).

use crate::seq;
use std::path::Path;

/// A version of a file: its label ("v05"), its path (a `#` pattern for a sequence) and its
/// number (for sorting).
#[derive(Clone, Debug, PartialEq)]
pub struct Version {
    pub label: String,
    pub path: String,
    pub num: u32,
}

/// Version tokens of `s`: `v` / `V` and digits, not glued to a letter or digit before, not
/// followed by a digit or a letter. (start, end, number).
fn tokens(s: &str) -> Vec<(usize, usize, u32)> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if (b[i] == b'v' || b[i] == b'V') && (i == 0 || !b[i - 1].is_ascii_alphanumeric()) {
            let mut j = i + 1;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 && (j == b.len() || !b[j].is_ascii_alphanumeric()) {
                if let Ok(n) = s[i + 1..j].parse() {
                    out.push((i, j, n));
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// The whole component is a version token ("v06").
fn version_dir(c: &str) -> Option<u32> {
    match tokens(c).as_slice() {
        [(0, e, n)] if *e == c.len() => Some(*n),
        _ => None,
    }
}

/// `s` with every token equal to `old` (case ignored) replaced by `new`.
fn swap_token(s: &str, old: &str, new: &str) -> String {
    let mut out = String::new();
    let mut last = 0;
    for (a, e, _) in tokens(s) {
        if s[a..e].eq_ignore_ascii_case(old) {
            out.push_str(&s[last..a]);
            out.push_str(new);
            last = e;
        }
    }
    out.push_str(&s[last..]);
    out
}

/// A file name in a comparable form: lower case, version tokens as `v*`, the frame number of
/// a sequence (last run of digits, or of `#`) as `#`.
fn shape(name: &str, as_seq: bool) -> String {
    let mut s = String::new();
    let mut last = 0;
    for (a, e, _) in tokens(name) {
        s.push_str(&name[last..a]);
        s.push_str("v*");
        last = e;
    }
    s.push_str(&name[last..]);
    let mut s = s.to_lowercase();
    if as_seq {
        // the frame field: the last run of digits or `#` (outside the version tokens, now `v*`)
        let b = s.as_bytes();
        if let Some(end) = (0..b.len()).rev().find(|&k| b[k].is_ascii_digit() || b[k] == b'#') {
            let mut start = end;
            while start > 0 && (b[start - 1].is_ascii_digit() || b[start - 1] == b'#') {
                start -= 1;
            }
            if !(start > 0 && b[start - 1] == b'*') {
                s.replace_range(start..=end, "#");
            }
        }
    }
    s
}

/// The file or sequence exists on disk.
pub fn exists(path: &str) -> bool {
    if seq::is_pattern(path) {
        seq::scan(path).is_some()
    } else {
        Path::new(path).is_file()
    }
}

/// In folder `dir`, the file (or sequence pattern, `as_seq`) whose name has the shape `want`
/// and carries version token `label` when it has one. Sorted listing, first match.
fn find_in(dir: &str, want: &str, as_seq: bool) -> Vec<String> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut names: Vec<String> = rd.flatten().filter(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false)).map(|e| e.file_name().to_string_lossy().to_string()).collect();
    names.sort();
    let mut out: Vec<String> = Vec::new();
    for n in names {
        if shape(&n, as_seq) != want {
            continue;
        }
        let full = format!("{dir}/{n}");
        let p = if as_seq { seq::detect(Path::new(&full)).map(|i| i.pattern).unwrap_or(full) } else { full };
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

/// Label of a version found from a file name: its last version token, else the file stem.
fn label_of(path: &str) -> (String, u32) {
    let name = path.rsplit('/').next().unwrap_or(path);
    match tokens(name).last() {
        Some(&(a, e, n)) => (name[a..e].to_string(), n),
        None => (name.split('.').next().unwrap_or(name).to_string(), 0),
    }
}

/// Short label of any path (the current Read, another file): its version folder or token.
pub fn label_for(path: &str) -> String {
    let p = path.replace('\\', "/");
    let parts: Vec<&str> = p.split('/').collect();
    if let Some(c) = parts[..parts.len().saturating_sub(1)].iter().rev().find(|c| version_dir(c).is_some()) {
        return c.to_string();
    }
    label_of(&p).0
}

/// The versions of `path` (a file or a `#` pattern), itself included, sorted by number.
pub fn discover(path: &str) -> Vec<Version> {
    let path = path.replace('\\', "/");
    let parts: Vec<&str> = path.split('/').collect();
    let mut out: Vec<Version> = Vec::new();
    let push = |out: &mut Vec<Version>, label: String, p: String, num: u32| {
        if !out.iter().any(|v| v.path.eq_ignore_ascii_case(&p)) {
            out.push(Version { label, path: p, num });
        }
    };
    let as_seq = seq::is_pattern(&path);
    let name = parts.last().copied().unwrap_or("");
    // 1. sibling version folders: the deepest folder named like "v06"
    if let Some(k) = (0..parts.len().saturating_sub(1)).rev().find(|&k| version_dir(parts[k]).is_some()) {
        let cur = parts[k];
        let parent = parts[..k].join("/");
        let mut sibs: Vec<(String, u32)> = std::fs::read_dir(if parent.is_empty() { "/" } else { &parent })
            .map(|rd| {
                rd.flatten()
                    .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
                    .filter_map(|e| {
                        let n = e.file_name().to_string_lossy().to_string();
                        version_dir(&n).map(|v| (n, v))
                    })
                    .collect()
            })
            .unwrap_or_default();
        sibs.sort_by_key(|s| s.1);
        for (sib, num) in sibs {
            if sib.eq_ignore_ascii_case(cur) {
                push(&mut out, sib, path.clone(), num);
                continue;
            }
            // the same path in the sibling folder, its tokens renamed (…_v06.#### → …_v05.####)
            let rest: Vec<String> = parts[k + 1..].iter().map(|c| swap_token(c, cur, &sib)).collect();
            let cand = format!("{parent}/{sib}/{}", rest.join("/"));
            if exists(&cand) {
                push(&mut out, sib, cand, num);
                continue;
            }
            // otherwise a file of the same shape in the same sub-folder (another padding…)
            let dir = cand.rsplit_once('/').map(|x| x.0.to_string()).unwrap_or_default();
            if let Some(f) = find_in(&dir, &shape(name, as_seq), as_seq).into_iter().next() {
                push(&mut out, sib, f, num);
            }
        }
    }
    // 2. version tokens in the file name, in the same folder
    if !tokens(name).is_empty() {
        if let Some((dir, _)) = path.rsplit_once('/') {
            for f in find_in(dir, &shape(name, as_seq), as_seq) {
                let (label, num) = label_of(&f);
                push(&mut out, label, f, num);
            }
        }
    }
    if !out.iter().any(|v| v.path.eq_ignore_ascii_case(&path)) {
        let (label, num) = (label_for(&path), label_of(&path).1);
        out.push(Version { label, path: path.clone(), num });
    }
    out.sort_by(|a, b| a.num.cmp(&b.num).then(a.path.cmp(&b.path)));
    // the same label twice (a folder and a file token): the file name tells them apart
    let labels: Vec<String> = out.iter().map(|v| v.label.clone()).collect();
    for v in out.iter_mut() {
        if labels.iter().filter(|l| **l == v.label).count() > 1 {
            v.label = format!("{} ({})", v.label, v.path.rsplit('/').next().unwrap_or(""));
        }
    }
    out
}

// ------------------------------------------------------------ version up / down / latest --

/// Which way version up / down / latest moves a path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Up,
    Down,
    Latest,
}

/// The last version token of a path, its folders included: (its text, its number).
pub fn last_version(path: &str) -> Option<(String, u32)> {
    tokens(path).last().map(|&(a, e, n)| (path[a..e].to_string(), n))
}

/// Version `n` written like `like`: the same letter, at least as many digits (`v003` and 4 give
/// `v004`, `V9` and 10 give `V10`).
fn version_text(like: &str, n: u32) -> String {
    let (letter, digits) = like.split_at(1);
    format!("{letter}{n:0w$}", w = digits.len())
}

/// `path` with every version token equal to `old` (any case) set to version `n`, each keeping its
/// letter and its padding: the folder and the file name move together.
pub fn with_version(path: &str, old: &str, n: u32) -> String {
    let mut out = String::new();
    let mut last = 0;
    for (a, e, _) in tokens(path) {
        if path[a..e].eq_ignore_ascii_case(old) {
            out.push_str(&path[last..a]);
            out.push_str(&version_text(&path[a..e], n));
            last = e;
        }
    }
    out.push_str(&path[last..]);
    out
}

/// Version up / down / latest of a Read's file: the next, previous or highest version found on
/// disk (`discover`, gaps skipped), None when there is none that way. The path keeps its own
/// writing (pattern, padding) when the same path with its version tokens changed exists; otherwise
/// it is the file found.
pub fn read_step(path: &str, step: Step) -> Option<String> {
    let (old, n) = last_version(path)?;
    let vs = discover(path);
    let pick = match step {
        Step::Up => vs.iter().find(|v| v.num > n),
        Step::Down => vs.iter().rev().find(|v| v.num < n),
        Step::Latest => vs.last().filter(|v| v.num > n),
    }?;
    let same = with_version(path, &old, pick.num);
    Some(if exists(&same) { same } else { pick.path.clone() })
}

/// Version up / down / latest of a Write's file: up and down move by one whether the file exists
/// or not (the next render goes there; down stops at 0); latest goes to the highest version found
/// on disk when it is above the current one.
pub fn write_step(path: &str, step: Step) -> Option<String> {
    let (old, n) = last_version(path)?;
    let to = match step {
        Step::Up => n.checked_add(1)?,
        Step::Down => n.checked_sub(1)?,
        Step::Latest => discover(path).last().map(|v| v.num).filter(|&m| m > n)?,
    };
    Some(with_version(path, &old, to))
}

// ------------------------------------------------------------ cameras --

/// End of a camera suffix starting at `m`: a run of digits, or a single letter, followed by
/// neither a letter nor a digit.
fn cam_suffix_end(b: &[u8], m: usize) -> Option<usize> {
    let mut e = m;
    while e < b.len() && b[e].is_ascii_digit() {
        e += 1;
    }
    if e == m && m < b.len() && b[m].is_ascii_alphabetic() {
        e = m + 1;
    }
    (e > m && (e == b.len() || !b[e].is_ascii_alphanumeric())).then_some(e)
}

/// Camera tokens of `s`: `cam` (any case) followed by digits or by one letter, not glued to a
/// letter or a digit on either side (`shot_cam01_v02`, `camA/`; not `camera`, not `webcam1`):
/// (start, start of the suffix, end).
fn cam_tokens(s: &str) -> Vec<(usize, usize, usize)> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 3 < b.len() {
        if b[i..i + 3].eq_ignore_ascii_case(b"cam") && (i == 0 || !b[i - 1].is_ascii_alphanumeric()) {
            if let Some(e) = cam_suffix_end(b, i + 3) {
                out.push((i, i + 3, e));
                i = e;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// The camera of a path: the suffix of its last camera token (`01`, `A`).
pub fn camera_of(path: &str) -> Option<String> {
    cam_tokens(path).last().map(|&(_, m, e)| path[m..e].to_string())
}

/// `path` with every camera token of camera `old` (any case) set to camera `new`.
pub fn with_camera(path: &str, old: &str, new: &str) -> String {
    let mut out = String::new();
    let mut last = 0;
    for (_, m, e) in cam_tokens(path) {
        if path[m..e].eq_ignore_ascii_case(old) {
            out.push_str(&path[last..m]);
            out.push_str(new);
            last = e;
        }
    }
    out.push_str(&path[last..]);
    out
}

/// Sort key of a camera suffix: digits by their number, letters in alphabetical order.
fn cam_key(s: &str) -> (u64, String) {
    match s.parse::<u64>() {
        Ok(n) => (n, String::new()),
        Err(_) => (0, s.to_ascii_lowercase()),
    }
}

/// The folder to list for the parent `parent` of a path component (`X:` lists the drive's root).
fn listable(parent: &str) -> String {
    if parent.is_empty() {
        "/".to_string()
    } else if parent.ends_with(':') {
        format!("{parent}/")
    } else {
        parent.to_string()
    }
}

/// The next (`forward`) or previous camera of a path that exists on disk: the cameras of the same
/// kind (numbers, or single letters) found beside each folder or file that names the current one,
/// in order, every token of the current camera changed at once. None when there is none that way.
pub fn camera_step(path: &str, forward: bool) -> Option<String> {
    let path = path.replace('\\', "/");
    let cur = camera_of(&path)?;
    let digits = cur.as_bytes()[0].is_ascii_digit();
    let parts: Vec<&str> = path.split('/').collect();
    let mut found: Vec<String> = Vec::new();
    for k in 1..parts.len() {
        let c = parts[k];
        for (_, cm, ce) in cam_tokens(c) {
            if !c[cm..ce].eq_ignore_ascii_case(&cur) {
                continue;
            }
            let Ok(rd) = std::fs::read_dir(listable(&parts[..k].join("/"))) else { continue };
            let head = &c[..cm];
            for ent in rd.flatten() {
                let name = ent.file_name().to_string_lossy().to_string();
                if name.len() <= cm || !name.is_char_boundary(cm) || !name[..cm].eq_ignore_ascii_case(head) {
                    continue;
                }
                let Some(ne) = cam_suffix_end(name.as_bytes(), cm) else { continue };
                let s = &name[cm..ne];
                if s.as_bytes()[0].is_ascii_digit() == digits && !found.iter().any(|f| f.eq_ignore_ascii_case(s)) {
                    found.push(s.to_string());
                }
            }
        }
    }
    found.sort_by_key(|s| cam_key(s));
    let here = cam_key(&cur);
    let way: Vec<&String> = if forward { found.iter().filter(|s| cam_key(s) > here).collect() } else { found.iter().rev().filter(|s| cam_key(s) < here).collect() };
    way.into_iter().map(|s| with_camera(&path, &cur, s)).find(|p| exists(p))
}

// ------------------------------------------------------------ search and replace --

/// `s` with each `find` replaced by `with`, left to right; `match_case` false: ASCII letters are
/// compared without their case. An empty `find` changes nothing.
pub fn replace_text(s: &str, find: &str, with: &str, match_case: bool) -> String {
    if find.is_empty() {
        return s.to_string();
    }
    if match_case {
        return s.replace(find, with);
    }
    let (ls, lf) = (s.to_ascii_lowercase(), find.to_ascii_lowercase());
    let mut out = String::new();
    let mut last = 0;
    for (i, _) in ls.match_indices(&lf) {
        out.push_str(&s[last..i]);
        out.push_str(with);
        last = i + find.len();
    }
    out.push_str(&s[last..]);
    out
}

// ------------------------------------------------------------ UDIM --

/// A UDIM texture set: its path with `<UDIM>` in place of the tile number, and its tiles found on
/// disk (number, file), sorted by number.
#[derive(Clone, Debug, PartialEq)]
pub struct UdimSet {
    pub pattern: String,
    pub tiles: Vec<(u32, String)>,
}

/// The UV square of UDIM tile `n`: 1001 is (0, 0), 1002 (1, 0), 1011 (0, 1).
pub fn udim_uv(n: u32) -> (u32, u32) {
    let k = n.saturating_sub(1001);
    (k % 10, k / 10)
}

/// A tile number: four digits from 1001 to 1999.
fn udim_number(s: &str) -> Option<u32> {
    if s.len() != 4 || !s.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    s.parse().ok().filter(|n| (1001..=1999).contains(n))
}

/// The UDIM token of a file name: its last run of exactly four digits from 1001 to 1999, not
/// glued to other digits: (start, end).
fn udim_token(name: &str) -> Option<(usize, usize)> {
    let b = name.as_bytes();
    let mut best = None;
    let mut i = 0;
    while i < b.len() {
        if !b[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if udim_number(&name[i..j]).is_some() {
            best = Some((i, j));
        }
        i = j;
    }
    best
}

/// The UDIM set of `path`: a path with `<UDIM>` (any case) in its file name, or any tile of the
/// set (`diffuse.1001.exr`). None when its folder holds no tile.
pub fn udim_tiles(path: &str) -> Option<UdimSet> {
    let path = path.replace('\\', "/");
    let (dir, name) = path.rsplit_once('/')?;
    let (head, tail) = match name.to_ascii_lowercase().find("<udim>") {
        Some(k) => (&name[..k], &name[k + 6..]),
        None => {
            let (a, e) = udim_token(name)?;
            (&name[..a], &name[e..])
        }
    };
    let mut tiles = Vec::new();
    for ent in std::fs::read_dir(listable(dir)).ok()?.flatten() {
        if !ent.file_type().is_ok_and(|t| t.is_file()) {
            continue;
        }
        let n = ent.file_name().to_string_lossy().to_string();
        let (h, t) = (head.len(), head.len() + 4);
        if n.len() != t + tail.len() || !n.is_char_boundary(h) || !n.is_char_boundary(t) {
            continue;
        }
        if !n[..h].eq_ignore_ascii_case(head) || !n[t..].eq_ignore_ascii_case(tail) {
            continue;
        }
        if let Some(k) = udim_number(&n[h..t]) {
            tiles.push((k, format!("{dir}/{n}")));
        }
    }
    tiles.sort();
    (!tiles.is_empty()).then(|| UdimSet { pattern: format!("{dir}/{head}<UDIM>{tail}"), tiles })
}

// ------------------------------------------------------------ on the nodes --

/// How a node's file path moves: to another version, or to the next (true) or previous camera.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathMove {
    Version(Step),
    Camera(bool),
}

impl crate::Engine {
    /// The file path of a Read or a Write (None for any other node).
    pub fn file_path_of(&self, id: usize) -> Option<String> {
        match self.graph.get(id).map(|n| &n.kind) {
            Some(crate::NodeKind::Read { path, .. }) | Some(crate::NodeKind::Write { path, .. }) => Some(path.clone()),
            _ => None,
        }
    }

    /// A Read or a Write given the file `p`. A Read opens it in its mode (still image or
    /// sequence), its frame range and its settings kept, as when a file is chosen in its panel; a
    /// Write only takes the path. Returns the path kept.
    pub fn set_file_path(&mut self, id: usize, p: &str) -> anyhow::Result<String> {
        match self.graph.get(id).map(|n| &n.kind) {
            Some(crate::NodeKind::Read { path, raw, .. }) => {
                let still = !path.is_empty() && !crate::is_timeline_read(path);
                let was_raw = raw.is_none() && self.read_raw_meta(id).is_some();
                let (src, keep) = self.read_file_as(Path::new(p), !still)?;
                if let Some(crate::NodeKind::Read { source, path, .. }) = self.graph.get_mut(id).map(|n| &mut n.kind) {
                    *source = src;
                    *path = keep.clone();
                }
                self.settle_raw_read(id, was_raw);
                // a video or sRGB image: shown as a player shows it
                self.settle_display_space(id);
                Ok(keep)
            }
            Some(crate::NodeKind::Write { .. }) => {
                if let Some(crate::NodeKind::Write { path, .. }) = self.graph.get_mut(id).map(|n| &mut n.kind) {
                    *path = p.to_string();
                }
                Ok(p.to_string())
            }
            _ => anyhow::bail!("not a Read or a Write"),
        }
    }

    /// The path node `id` moves to (`mv`), None when there is nothing that way. The disk is looked
    /// at through the scene's path rules (`resolve_path`); the path is written as the scene writes
    /// it (variables, relative folder) when that writing leads to the same file.
    pub fn moved_path(&self, id: usize, mv: PathMove) -> Option<String> {
        let path = self.file_path_of(id)?;
        let write = matches!(self.graph.get(id).map(|n| &n.kind), Some(crate::NodeKind::Write { .. }));
        let resolved = self.resolve_path(&path).replace('\\', "/");
        let new = match mv {
            PathMove::Version(s) if write => write_step(&resolved, s),
            PathMove::Version(s) => read_step(&resolved, s),
            PathMove::Camera(forward) => camera_step(&resolved, forward),
        }?;
        let written = match mv {
            PathMove::Version(_) => last_version(&path).zip(last_version(&new)).map(|((old, _), (_, n))| with_version(&path, &old, n)),
            PathMove::Camera(_) => camera_of(&path).zip(camera_of(&new)).map(|(old, cam)| with_camera(&path, &old, &cam)),
        };
        Some(written.filter(|w| *w != path && crate::paths::same(&self.resolve_path(w), &new)).unwrap_or(new))
    }

    /// Moves the file path of each Read and Write of `ids` (`mv`). Returns the nodes moved (node,
    /// new path) and a message for each one that did not move (no version or camera that way, a
    /// file that does not open).
    pub fn move_paths(&mut self, ids: &[usize], mv: PathMove) -> (Vec<(usize, String)>, Vec<String>) {
        let (mut moved, mut missed) = (Vec::new(), Vec::new());
        for &id in ids {
            if self.file_path_of(id).is_none() {
                continue;
            }
            let name = self.graph.get(id).map(|n| n.name.clone()).unwrap_or_default();
            match self.moved_path(id, mv) {
                Some(p) => match self.set_file_path(id, &p) {
                    Ok(keep) => moved.push((id, keep)),
                    Err(e) => missed.push(format!("{name}: {e:#}")),
                },
                None => missed.push(match mv {
                    PathMove::Version(Step::Up) => format!("{name}: no later version"),
                    PathMove::Version(Step::Down) => format!("{name}: no earlier version"),
                    PathMove::Version(Step::Latest) => format!("{name}: already the latest version"),
                    PathMove::Camera(_) => format!("{name}: no other camera that way"),
                }),
            }
        }
        (moved, missed)
    }

    /// Ctrl+Alt+V (`Graph::paste_values`): a Read given another file opens it (a file that does not
    /// open leaves the Read black, its path kept). Returns the nodes changed, None when `text` is
    /// no copy of nodes.
    pub fn paste_values(&mut self, text: &str, targets: &[usize]) -> Option<Vec<usize>> {
        let before: Vec<Option<String>> = targets.iter().map(|&t| self.file_path_of(t)).collect();
        let changed = self.graph.paste_values(text, targets)?;
        for (&t, old) in targets.iter().zip(before) {
            let Some(crate::NodeKind::Read { path, .. }) = self.graph.get(t).map(|n| &n.kind) else { continue };
            if !changed.contains(&t) || old.as_deref() == Some(path.as_str()) {
                continue;
            }
            let p = path.clone();
            let _ = self.set_file_path_or_black(t, &p);
        }
        Some(changed)
    }

    /// `set_file_path`, the path kept even when its file does not open: the Read then shows black,
    /// as in a scene opened where its files are missing, and the error is returned.
    pub fn set_file_path_or_black(&mut self, id: usize, p: &str) -> Result<String, String> {
        match self.set_file_path(id, p) {
            Ok(keep) => Ok(keep),
            Err(e) => {
                if matches!(self.graph.get(id).map(|n| &n.kind), Some(crate::NodeKind::Read { .. })) {
                    let i = self.stand_in(&self.resolve_path(p));
                    if let Some(crate::NodeKind::Read { source, path, .. }) = self.graph.get_mut(id).map(|n| &mut n.kind) {
                        *source = i;
                        *path = p.to_string();
                    }
                }
                Err(format!("{e:#}"))
            }
        }
    }

    /// Search and replace in the file paths of the Reads and Writes of `ids`: (node, path, new
    /// path) of each path the replacement changes.
    pub fn replace_preview(&self, ids: &[usize], find: &str, with: &str, match_case: bool) -> Vec<(usize, String, String)> {
        ids.iter()
            .filter_map(|&id| {
                let p = self.file_path_of(id)?;
                let new = replace_text(&p, find, with, match_case);
                (new != p).then_some((id, p, new))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_tokens() {
        assert_eq!(tokens("shot_v05.0001.exr"), vec![(5, 8, 5)]);
        assert_eq!(tokens("v06"), vec![(0, 3, 6)]);
        assert!(tokens("rev05").is_empty());
        assert!(tokens("v05a").is_empty());
        assert_eq!(version_dir("V012"), Some(12));
        assert_eq!(version_dir("v06_old"), None);
        assert_eq!(swap_token("a_v06.####.exr", "v06", "v05"), "a_v05.####.exr");
        assert_eq!(shape("a_V06.0001.exr", true), "a_v*.#.exr");
        assert_eq!(shape("a_v06.####.exr", true), "a_v*.#.exr");
        assert_eq!(shape("cam_SHA06_v02.0001.png", false), "cam_sha06_v*.0001.png");
        assert_eq!(label_for("X:/P/RENDER/v06/a/a_v06.0001.exr"), "v06");
        assert_eq!(label_for("X:/P/a_v03.png"), "v03");
    }

    /// A temporary tree: RENDER/v04 (no matching file), v05 and v06 (sequences), and a COMPO
    /// folder with tokens in the file names.
    #[test]
    fn discovers_folders_and_tokens() {
        let root = std::env::temp_dir().join(format!("adam_versions_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mk = |rel: &str| {
            let p = root.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"x").unwrap();
        };
        for v in ["v05", "v06"] {
            for f in 1..=3 {
                mk(&format!("RENDER/{v}/beauty/beauty_{v}.{f:04}.exr"));
            }
        }
        mk("RENDER/v04/other/other_v04.0001.exr");
        mk("COMPO/shot_v01.png");
        mk("COMPO/shot_v02.png");
        mk("COMPO/shot_v02_alt.png");
        let r = root.to_string_lossy().replace('\\', "/");
        let vs = discover(&format!("{r}/RENDER/v06/beauty/beauty_v06.####.exr"));
        let labels: Vec<&str> = vs.iter().map(|v| v.label.as_str()).collect();
        assert_eq!(labels, ["v05", "v06"]);
        assert_eq!(vs[0].path, format!("{r}/RENDER/v05/beauty/beauty_v05.####.exr"));
        let vs = discover(&format!("{r}\\COMPO\\shot_v02.png"));
        let labels: Vec<&str> = vs.iter().map(|v| v.label.as_str()).collect();
        assert_eq!(labels, ["v01", "v02"]);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A temporary folder of its own for a test, emptied; its path with `/`.
    fn tree(name: &str, files: &[&str]) -> (std::path::PathBuf, String) {
        let root = std::env::temp_dir().join(format!("adam_versions_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for f in files {
            let p = root.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"x").unwrap();
        }
        let r = root.to_string_lossy().replace('\\', "/");
        (root, r)
    }

    #[test]
    fn version_numbers_move_with_their_padding() {
        assert_eq!(last_version("X:/R/v006/a_v006.####.exr"), Some(("v006".into(), 6)));
        assert_eq!(with_version("X:/R/v006/a_v006.####.exr", "v006", 7), "X:/R/v007/a_v007.####.exr");
        assert_eq!(with_version("X:/R/V9/a_v9.exr", "v9", 10), "X:/R/V10/a_v10.exr");
        // another version token is left alone
        assert_eq!(with_version("X:/v02/a_v005.exr", "v005", 6), "X:/v02/a_v006.exr");
        assert_eq!(write_step("X:/out/comp_v003.####.exr", Step::Up).as_deref(), Some("X:/out/comp_v004.####.exr"));
        assert_eq!(write_step("X:/out/comp_v003.####.exr", Step::Down).as_deref(), Some("X:/out/comp_v002.####.exr"));
        assert_eq!(write_step("X:/out/comp_v000.exr", Step::Down), None);
        assert_eq!(write_step("X:/out/comp.exr", Step::Up), None);
    }

    /// Reads move to the versions that exist (gaps skipped); Writes to the next number, and to the
    /// highest version on disk for latest.
    #[test]
    fn steps_follow_the_disk() {
        let (root, r) = tree(
            "steps",
            &["COMPO/shot_v01.png", "COMPO/shot_v02.png", "COMPO/shot_v04.png", "R/v05/b/b_v05.0001.exr", "R/v05/b/b_v05.0002.exr", "R/v07/b/b_v07.0001.exr", "R/v07/b/b_v07.0002.exr"],
        );
        let c = |v: &str| format!("{r}/COMPO/shot_{v}.png");
        assert_eq!(read_step(&c("v02"), Step::Up), Some(c("v04")));
        assert_eq!(read_step(&c("v02"), Step::Down), Some(c("v01")));
        assert_eq!(read_step(&c("v01"), Step::Latest), Some(c("v04")));
        assert_eq!(read_step(&c("v04"), Step::Up), None);
        assert_eq!(read_step(&c("v04"), Step::Latest), None);
        assert_eq!(read_step(&c("v01"), Step::Down), None);
        let s = |v: &str| format!("{r}/R/{v}/b/b_{v}.####.exr");
        assert_eq!(read_step(&s("v05"), Step::Up), Some(s("v07")));
        assert_eq!(read_step(&s("v07"), Step::Down), Some(s("v05")));
        // a Write: the next number even when it is not rendered yet; latest: what is on disk
        assert_eq!(write_step(&c("v04"), Step::Up), Some(c("v05")));
        assert_eq!(write_step(&c("v01"), Step::Latest), Some(c("v04")));
        assert_eq!(write_step(&c("v04"), Step::Latest), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn camera_tokens() {
        assert_eq!(camera_of("X:/s/cam01/b_cam01.exr").as_deref(), Some("01"));
        assert_eq!(camera_of("X:/s/plate_camA.exr").as_deref(), Some("A"));
        assert_eq!(camera_of("X:/s/camera01/a.exr"), None);
        assert_eq!(camera_of("X:/s/webcam1.exr"), None);
        assert_eq!(camera_of("X:/s/camAB.exr"), None);
        assert_eq!(with_camera("X:/s/CAM01/b_cam01.exr", "01", "02"), "X:/s/CAM02/b_cam02.exr");
    }

    #[test]
    fn cameras_follow_the_disk() {
        let (root, r) = tree(
            "cams",
            &["cam01/b_cam01.0001.exr", "cam02/b_cam02.0001.exr", "cam03/other.exr", "cam10/b_cam10.0001.exr", "p/plate_camA.exr", "p/plate_camC.exr"],
        );
        let s = |c: &str| format!("{r}/cam{c}/b_cam{c}.####.exr");
        assert_eq!(camera_step(&s("01"), true), Some(s("02")));
        // cam03 has no such file: skipped
        assert_eq!(camera_step(&s("02"), true), Some(s("10")));
        assert_eq!(camera_step(&s("10"), false), Some(s("02")));
        assert_eq!(camera_step(&s("01"), false), None);
        let p = |c: &str| format!("{r}/p/plate_cam{c}.exr");
        assert_eq!(camera_step(&p("A"), true), Some(p("C")));
        assert_eq!(camera_step(&p("C"), true), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn replace_in_text() {
        assert_eq!(replace_text("X:/Shots/SH010/sh010_v01.exr", "sh010", "sh020", false), "X:/Shots/sh020/sh020_v01.exr");
        assert_eq!(replace_text("X:/Shots/SH010/sh010_v01.exr", "sh010", "sh020", true), "X:/Shots/SH010/sh020_v01.exr");
        assert_eq!(replace_text("abc", "", "x", false), "abc");
    }

    #[test]
    fn udim_sets() {
        let (root, r) = tree("udim", &["tex/diffuse.1001.exr", "tex/diffuse.1002.exr", "tex/diffuse.1011.exr", "tex/diffuse.0001.exr", "tex/rough.1001.exr"]);
        let set = udim_tiles(&format!("{r}/tex/diffuse.1002.exr")).unwrap();
        assert_eq!(set.pattern, format!("{r}/tex/diffuse.<UDIM>.exr"));
        assert_eq!(set.tiles.iter().map(|t| t.0).collect::<Vec<_>>(), [1001, 1002, 1011]);
        assert_eq!(set.tiles[2].1, format!("{r}/tex/diffuse.1011.exr"));
        assert_eq!(udim_tiles(&format!("{r}/tex/diffuse.<udim>.exr")).unwrap().tiles.len(), 3);
        assert_eq!(udim_tiles(&format!("{r}/tex/diffuse.0001.exr")), None);
        assert_eq!(udim_uv(1001), (0, 0));
        assert_eq!(udim_uv(1012), (1, 1));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Real render folders (read-only listing): `GEAR_COMP_TEST_SHOT` a render frame, `GEAR_COMP_TEST_COMPO` a
    /// compo frame of the same shot, with versions beside them;
    /// `cargo test -p adam-view --release versions::tests::project -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn project() {
        let (Ok(p), Ok(compo)) = (std::env::var("GEAR_COMP_TEST_SHOT"), std::env::var("GEAR_COMP_TEST_COMPO")) else {
            eprintln!("GEAR_COMP_TEST_SHOT / GEAR_COMP_TEST_COMPO not set: skipped");
            return;
        };
        let p = p.as_str();
        let vs = discover(p);
        for v in &vs {
            println!("{:10} {}", v.label, v.path);
        }
        assert!(vs.iter().any(|v| v.path == p));
        assert!(vs.len() > 1, "no other version beside it");
        let vs = discover(&compo);
        for v in &vs {
            println!("{:10} {}", v.label, v.path);
        }
        assert!(vs.len() > 1, "no other version beside it");
    }
}
