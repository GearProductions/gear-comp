//! Agent tools for trying things safely and for scripts: graph checkpoints (`checkpoint`,
//! `revert`, `list_checkpoints`), several tools in one call (`batch`) and pixel exchange with
//! NumPy (`export_pixels`, `import_pixels`). Declared in `agent::tool_specs`, run from
//! `agent::call`.

use crate::*;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};

/// Checkpoints kept per engine, and the memory they may take (graph snapshots in RON: a few KB
/// for most scenes, a few MB with heavy paint strokes); the oldest go first.
pub const MAX_CHECKPOINTS: usize = 50;
pub const MAX_CHECKPOINT_BYTES: usize = 256 << 20;
/// Calls in one batch.
pub const MAX_BATCH: usize = 1000;
/// Values `export_pixels` writes without `force` (an 8K × 8K RGBA image: 1 GB of float32).
pub const MAX_EXPORT_VALUES: usize = 8192 * 8192 * 4;
/// Pixels `import_pixels` takes (8192 × 8192).
pub const MAX_IMPORT_PIXELS: usize = 1 << 26;

/// One snapshot of the graph (the text undo keeps), with what identifies it.
pub struct Checkpoint {
    pub id: u64,
    pub label: String,
    /// Scene it belongs to (`Engine::scene_session`): a revert into another scene is refused,
    /// also between two untitled ones; and its path (`Engine::scene_name`), for display.
    pub session: u64,
    pub scene: String,
    pub ron: String,
    pub nodes: usize,
    pub frame: i32,
    pub at: std::time::Instant,
}

/// The checkpoints of an engine, oldest first.
#[derive(Default)]
pub struct Checkpoints {
    pub list: VecDeque<Checkpoint>,
    next: u64,
}

impl Checkpoints {
    fn bytes(&self) -> usize {
        self.list.iter().map(|c| c.ron.len()).sum()
    }

    /// Keeps `c` (its id given here); the oldest dropped past the bounds. Returns the ids dropped.
    fn push(&mut self, mut c: Checkpoint) -> (u64, Vec<u64>) {
        self.next += 1;
        c.id = self.next;
        self.list.push_back(c);
        let mut dropped = Vec::new();
        while self.list.len() > 1 && (self.list.len() > MAX_CHECKPOINTS || self.bytes() > MAX_CHECKPOINT_BYTES) {
            if let Some(o) = self.list.pop_front() {
                dropped.push(o.id);
            }
        }
        (self.next, dropped)
    }
}

/// A number no engine of this process has had as its scene session.
pub(crate) fn next_session() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

impl Engine {
    /// The graph now belongs to another scene (New, Open, a scene loaded): checkpoints taken
    /// before it can no longer be reverted to.
    pub fn new_scene_session(&mut self) {
        self.scene_session = next_session();
    }
}

/// `checkpoint {label?}`.
pub fn checkpoint(e: &mut Engine, a: &Value) -> Result<Value, String> {
    let label = a.get("label").and_then(Value::as_str).unwrap_or_default().trim().to_string();
    let nodes = e.graph.ids().count();
    let c = Checkpoint {
        id: 0,
        label: label.clone(),
        session: e.scene_session,
        scene: e.scene_name.clone(),
        ron: e.graph.to_ron_string(),
        nodes,
        frame: e.graph.frame,
        at: std::time::Instant::now(),
    };
    let (id, dropped) = e.checkpoints.push(c);
    let mut out = json!({"id": id, "label": label, "nodes": nodes});
    if !dropped.is_empty() {
        out["dropped_oldest"] = json!(dropped);
    }
    Ok(out)
}

/// `list_checkpoints`.
pub fn list_checkpoints(e: &Engine) -> Value {
    let list: Vec<Value> = e
        .checkpoints
        .list
        .iter()
        .map(|c| json!({"id": c.id, "label": c.label, "nodes": c.nodes, "frame": c.frame, "scene": c.scene, "seconds_ago": c.at.elapsed().as_secs(), "this_scene": c.session == e.scene_session}))
        .collect();
    json!({"checkpoints": list, "max": MAX_CHECKPOINTS})
}

/// `revert {id}`: the graph of the checkpoint, the current frame kept, Reads attached to their
/// files again (as undo does).
pub fn revert(e: &mut Engine, a: &Value) -> Result<Value, String> {
    let id = a.get("id").and_then(Value::as_u64).ok_or("missing argument “id” (from checkpoint or list_checkpoints)")?;
    let c = e
        .checkpoints
        .list
        .iter()
        .find(|c| c.id == id)
        .ok_or_else(|| format!("no checkpoint {id} (list_checkpoints gives those kept; only the last {MAX_CHECKPOINTS} are)"))?;
    if c.session != e.scene_session {
        let name = |s: &str| if s.is_empty() { "untitled".to_string() } else { s.to_string() };
        let (was, now) = (name(&c.scene), name(&e.scene_name));
        let which = if was == now { format!("an earlier {was} scene: another one was made or opened since") } else { was };
        return Err(format!("checkpoint {id} belongs to another scene ({which}): not reverted"));
    }
    let g = Graph::from_ron_str(&c.ron).map_err(|err| format!("checkpoint {id} unreadable: {err}"))?;
    let (label, nodes) = (c.label.clone(), c.nodes);
    let f = e.graph.frame;
    e.graph = g;
    e.graph.frame = f;
    e.graph.apply_anim(f as f32);
    let missing = e.resolve_reads();
    Ok(json!({"ok": true, "id": id, "label": label, "nodes": nodes, "frame": e.graph.frame, "missing_files": missing}))
}

// Batches running now on this thread: `agent::call` leaves the graph's rehash to the end of
// the outermost one.
thread_local! {
    static BATCH_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

pub(crate) fn in_batch() -> bool {
    BATCH_DEPTH.with(|d| d.get() > 0)
}

thread_local! {
    static REHASHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(crate) fn note_rehash() {
    REHASHES.with(|r| r.set(r.get() + 1));
}

/// Graph rehashes `agent::call` made on this thread (tests: a batch makes one).
pub fn tool_rehashes() -> u64 {
    REHASHES.with(|r| r.get())
}

/// Decrements the depth even if a call panics.
struct Depth;

impl Drop for Depth {
    fn drop(&mut self) {
        BATCH_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// `batch {calls: [{tool, args}], stop_on_error?}`: each call through `run`, the same
/// dispatcher as a call alone (its checks and permissions: in the window, its window-only
/// tools and gates).
pub fn batch(a: &Value, mut run: impl FnMut(&str, &Value) -> Result<Value, String>) -> Result<Value, String> {
    let calls = a.get("calls").and_then(Value::as_array).ok_or("missing argument “calls”: a list of {\"tool\": name, \"args\": {…}}")?;
    if calls.is_empty() {
        return Err("“calls” is empty".into());
    }
    if calls.len() > MAX_BATCH {
        return Err(format!("{} calls: at most {MAX_BATCH} per batch (split it)", calls.len()));
    }
    let stop = a.get("stop_on_error").and_then(Value::as_bool).unwrap_or(true);
    BATCH_DEPTH.with(|d| d.set(d.get() + 1));
    let _depth = Depth;
    let mut results = Vec::with_capacity(calls.len());
    let mut stopped = None;
    for (k, c) in calls.iter().enumerate() {
        let r = match c.get("tool").and_then(Value::as_str) {
            None => Err("each call needs “tool” (a tool name) and “args”".to_string()),
            Some("batch") => Err("a batch cannot contain another batch: put its calls in this one".to_string()),
            // Do not turn malformed save arguments into a plain Save.
            Some("save_scene") => run("save_scene", c.get("args").unwrap_or(&json!({}))),
            Some(tool) => run(tool, c.get("args").filter(|v| !v.is_null()).unwrap_or(&json!({}))),
        };
        let failed = r.is_err();
        results.push(match r {
            Ok(v) => json!({"ok": true, "result": v}),
            Err(err) => json!({"ok": false, "error": err}),
        });
        if failed && stop {
            stopped = Some(k);
            break;
        }
    }
    let failed = results.iter().filter(|r| r["ok"] == false).count();
    let mut out = json!({"results": results, "ran": results.len(), "failed": failed});
    if let Some(k) = stopped {
        out["stopped_at"] = json!(k);
    }
    Ok(out)
}

/// The exchange folder in Gear Comp's cache (created).
fn exchange_dir() -> Result<PathBuf, String> {
    let d = adam_core::platform::cache_dir().join("exchange");
    std::fs::create_dir_all(&d).map_err(|err| format!("{}: {err}", d.display()))?;
    Ok(d)
}

/// A file name part made of letters, digits, '-' and '_'.
fn clean(s: &str) -> String {
    let c: String = s.chars().map(|c| if c.is_alphanumeric() || c == '-' { c } else { '_' }).collect();
    if c.is_empty() {
        "image".into()
    } else {
        c
    }
}

/// A new name in the exchange folder: never an existing file (a Read keeps the image of a path
/// opened once, so an import never reuses a name).
fn fresh(dir: &Path, stem: &str, ext: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
    (0..)
        .map(|k| dir.join(format!("{stem}_{t}_{}_{k}_x.{ext}", std::process::id())))
        .find(|p| !p.exists())
        .unwrap_or_else(|| dir.join(format!("{stem}.{ext}")))
}

/// The file `export_pixels` may write at the `path` it was given: a `.npy` file (any case), not a
/// folder; an existing file only with `overwrite` (and only a `.npy` one, which the extension
/// already ensures). Checked before the pixels are computed and again just before writing.
pub fn export_path(path: &str, overwrite: bool) -> Result<PathBuf, String> {
    let p = PathBuf::from(path.trim());
    if !p.extension().is_some_and(|x| x.eq_ignore_ascii_case("npy")) {
        return Err(format!("“path” must be a .npy file (got “{}”): export_pixels writes NumPy files only", path.trim()));
    }
    match std::fs::symlink_metadata(&p) {
        Ok(m) if m.is_dir() => Err(format!("{} is a folder: give a file name ending in .npy", p.display())),
        Ok(_) if !overwrite => Err(format!("{} exists: give overwrite: true to replace it, or another path (or none: a new file in Gear Comp's cache)", p.display())),
        _ => Ok(p),
    }
}

/// `export_pixels {id, frame?, rect?, layer?, level?, path?, overwrite?, force?}`.
pub fn export_pixels(e: &mut Engine, a: &Value) -> Result<Value, String> {
    let id = a.get("id").and_then(Value::as_u64).ok_or("missing argument “id”")? as usize;
    let name = e.graph.get(id).map(|n| n.name.clone()).ok_or_else(|| format!("no node with id {id}"))?;
    let overwrite = a.get("overwrite").and_then(Value::as_bool).unwrap_or(false);
    let given = a.get("path").and_then(Value::as_str).filter(|s| !s.trim().is_empty());
    if let Some(p) = given {
        export_path(p, overwrite)?;
    }
    let layer = a.get("layer").and_then(Value::as_str).filter(|s| !s.trim().is_empty()).unwrap_or(RGBA).trim().to_string();
    let level = a.get("level").and_then(Value::as_u64).unwrap_or(0);
    if level > 8 {
        return Err("“level” goes from 0 (full resolution) to 8".into());
    }
    let level = level as u32;
    let layers = e.graph.layers(id, &e.sources);
    let desc = layers.iter().find(|l| l.name == layer);
    if desc.is_none() && layer != RGBA {
        return Err(format!(
            "no layer “{layer}” in this node (its layers: {})",
            layers.iter().map(|l| l.name.as_str()).collect::<Vec<_>>().join(", ")
        ));
    }
    let names: Vec<String> = match desc.map(|d| d.channels.clone()).filter(|c| !c.is_empty() && layer != RGBA) {
        Some(c) => c.into_iter().take(4).collect(),
        None => ["r", "g", "b", "a"].map(String::from).to_vec(),
    };
    let ch = names.len();
    // the frame asked for, the user's frame put back afterwards
    let old = e.graph.frame;
    let frame = a.get("frame").and_then(Value::as_i64).map(|f| f as i32);
    if let Some(f) = frame {
        e.set_frame(f);
    }
    let r = export_at(e, id, &layer, level, ch, a);
    if frame.is_some_and(|f| f != old) {
        e.set_frame(old);
    }
    let (px, (w, h), rect) = r?;
    let path = match given {
        Some(p) => export_path(p, overwrite)?,
        None => fresh(&exchange_dir()?, &format!("{}_{}", clean(&name), clean(&layer)), "npy"),
    };
    if let Some(d) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(d).map_err(|err| format!("{}: {err}", d.display()))?;
    }
    crate::npy::write_f32(&path, &[h, w, ch], &px)?;
    Ok(json!({
        "path": path.to_string_lossy().replace('\\', "/"),
        "width": w,
        "height": h,
        "channels": ch,
        "dtype": "float32",
        "shape": [h, w, ch],
        "channel_names": names,
        "layer": layer,
        "level": level,
        "rect": rect,
        "frame": frame.unwrap_or(old),
    }))
}

/// The pixels of `layer` over the rect, at `level`, `ch` values per pixel, rows from the top.
/// Returns them, (width, height) and the rect read in full-resolution pixels.
#[allow(clippy::type_complexity)]
fn export_at(e: &mut Engine, id: usize, layer: &str, level: u32, ch: usize, a: &Value) -> Result<(Vec<f32>, (usize, usize), [u32; 4]), String> {
    e.graph.rehash(&e.sources);
    crate::agent::wait_meshes(e, id, layer);
    let (w, h) = e.graph.size(id, &e.sources);
    if w <= 1 && h <= 1 {
        return Err("empty image (nothing connected?)".into());
    }
    let (lw, lh) = level_size(w, h, level);
    let s = (1u32 << level) as f32;
    let r = match a.get("rect").and_then(Value::as_array) {
        Some(v) if v.len() == 4 && v.iter().all(Value::is_number) => {
            let f: Vec<f32> = v.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
            [f[0], f[1], f[2], f[3]]
        }
        Some(_) => return Err("“rect” is [x0, y0, x1, y1] in full-resolution pixels, y down".into()),
        None => [0.0, 0.0, w as f32, h as f32],
    };
    let x0 = ((r[0].min(r[2]) / s).floor().max(0.0) as u32).min(lw);
    let y0 = ((r[1].min(r[3]) / s).floor().max(0.0) as u32).min(lh);
    let x1 = ((r[0].max(r[2]) / s).ceil().max(0.0) as u32).min(lw);
    let y1 = ((r[1].max(r[3]) / s).ceil().max(0.0) as u32).min(lh);
    if x1 <= x0 || y1 <= y0 {
        return Err(format!("rectangle outside the image ({w} x {h} at full resolution)"));
    }
    let (rw, rh) = ((x1 - x0) as usize, (y1 - y0) as usize);
    if rw * rh * ch > MAX_EXPORT_VALUES && !a.get("force").and_then(Value::as_bool).unwrap_or(false) {
        return Err(format!("{rw} x {rh} x {ch} values: more than 8192 x 8192 x 4; give a rect, a level, or force: true"));
    }
    let mark = e.gpu_mark();
    let t = TILE;
    let tiles: Vec<TileCoord> = (y0 / t..=(y1 - 1) / t).flat_map(|ty| (x0 / t..=(x1 - 1) / t).map(move |tx| TileCoord { tx, ty })).collect();
    let float = e.layer_is_float(id, layer);
    let mut px = vec![0f32; rw * rh * ch];
    let n = SLOT_U32 as usize;
    // bands of tiles, halved when the video memory is short (as a render does)
    let (mut next, mut band) = (0, 64usize);
    while next < tiles.len() {
        let part = &tiles[next..(next + band).min(tiles.len())];
        e.begin_frame();
        let refs = e.eval(id, layer, level, part);
        e.end_frame();
        if e.stats.out_of_memory > 0 {
            e.discard_frame();
            if band == 1 {
                return Err("not enough video memory to compute one tile of this node".into());
            }
            band = (band / 2).max(1);
            continue;
        }
        let words: Vec<Vec<u32>> =
            if float { refs.iter().map(|&rf| if rf[0] == NONE { Vec::new() } else { e.read_tile(rf) }).collect() } else { e.read_tiles_half(&refs) };
        for (tc, wd) in part.iter().zip(&words) {
            if wd.is_empty() {
                continue; // empty tile: black
            }
            let (d0, d1) = (&wd[..n], wd.get(n..2 * n));
            for y in (tc.ty * t).max(y0)..((tc.ty + 1) * t).min(y1) {
                for x in (tc.tx * t).max(x0)..((tc.tx + 1) * t).min(x1) {
                    let v = crate::vectorblur::vb_raw(float && d1.is_some(), d0, d1, ((y - tc.ty * t) * t + (x - tc.tx * t)) as usize);
                    let o = (((y - y0) as usize * rw) + (x - x0) as usize) * ch;
                    px[o..o + ch].copy_from_slice(&v[..ch]);
                }
            }
        }
        next += part.len();
    }
    if let Some(f) = e.gpu_failure_since(mark) {
        return Err(f);
    }
    let full = |v: u32| v << level;
    Ok((px, (rw, rh), [full(x0), full(y0), full(x1).min(w), full(y1).min(h)]))
}

/// `import_pixels {path, name?, x?, y?}`.
pub fn import_pixels(e: &mut Engine, a: &Value) -> Result<Value, String> {
    let src = a.get("path").and_then(Value::as_str).filter(|s| !s.trim().is_empty()).ok_or("missing argument “path” (a .npy file)")?;
    // the header first: shape and size checked before the data is read
    let (head, _) = crate::npy::peek_header(Path::new(src.trim()))?;
    let (h, w, c) = match head.shape[..] {
        [h, w] => (h, w, 1),
        [h, w, c] if matches!(c, 1 | 3 | 4) => (h, w, c),
        _ => {
            return Err(format!("shape {:?} not supported: (height, width), (height, width, 1), (height, width, 3) or (height, width, 4)", head.shape))
        }
    };
    if w == 0 || h == 0 {
        return Err("empty image".into());
    }
    if w.checked_mul(h).is_none_or(|n| n > MAX_IMPORT_PIXELS) {
        return Err(format!("{w} x {h}: more than {MAX_IMPORT_PIXELS} pixels (8192 x 8192); import a smaller image, or it in parts"));
    }
    let arr = crate::npy::read(Path::new(src.trim()))?;
    // one channel: a matte (r = g = b = a), three: opaque
    let mut rgba = vec![0f32; w * h * 4];
    for (p, v) in rgba.chunks_exact_mut(4).zip(arr.data.chunks_exact(c)) {
        match c {
            1 => p.fill(v[0]),
            3 => p.copy_from_slice(&[v[0], v[1], v[2], 1.0]),
            _ => p.copy_from_slice(v),
        }
    }
    let base = a.get("name").and_then(Value::as_str).filter(|s| !s.trim().is_empty()).unwrap_or("Import").trim().to_string();
    let exr = fresh(&exchange_dir()?, &clean(&base), "exr");
    adam_exr::write_rgba(&exr, w, h, &rgba, arr.half).map_err(|err| err.to_string())?;
    let (source, keep) = e.read_file_as(&exr, false).map_err(|err| format!("{}: {err}", exr.display()))?;
    let pos = match (a.get("x").and_then(Value::as_f64), a.get("y").and_then(Value::as_f64)) {
        (Some(x), Some(y)) => [x as f32, y as f32],
        _ => {
            // right of the graph, level with its top
            let (mut x, mut y) = (f32::MIN, f32::MAX);
            for n in e.graph.ids().filter_map(|i| e.graph.get(i)) {
                x = x.max(n.pos[0] + crate::NODE_W);
                y = y.min(n.pos[1]);
            }
            if x == f32::MIN {
                [0.0, 0.0]
            } else {
                [x + 200.0, y]
            }
        }
    };
    // its own name (expressions read nodes by name): "Import", then "Import1", "Import2"…
    let name = if e.graph.ids().filter_map(|i| e.graph.get(i)).any(|n| n.name == base) { e.graph.unique_name(&base) } else { base };
    let id = e.graph.add(&name, NodeKind::read(source, keep), vec![], pos);
    Ok(
        json!({"id": id, "name": e.graph.get(id).map(|n| n.name.clone()), "width": w, "height": h, "channels": c, "path": exr.to_string_lossy().replace('\\', "/")}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// export_pixels writes only .npy files, never a folder, and an existing file only when asked.
    #[test]
    fn export_paths() {
        let dir = std::env::temp_dir().join(format!("adam_export_path_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("folder.npy")).unwrap();
        let shot = dir.join("shot.adam");
        std::fs::write(&shot, "scene").unwrap();
        let s = |p: &Path| p.to_string_lossy().to_string();
        // not a .npy: refused, even with overwrite (the scene untouched)
        for ow in [false, true] {
            assert!(export_path(&s(&shot), ow).unwrap_err().contains("must be a .npy file"));
            assert!(export_path(&s(&dir.join("x.npy.txt")), ow).unwrap_err().contains("must be a .npy file"));
            assert!(export_path(&s(&dir.join("noext")), ow).unwrap_err().contains("must be a .npy file"));
            assert!(export_path(&s(&dir.join("folder.npy")), ow).unwrap_err().contains("is a folder"));
        }
        assert_eq!(std::fs::read_to_string(&shot).unwrap(), "scene");
        // a new .npy (any case); an existing one only with overwrite
        assert_eq!(export_path(&format!("  {}  ", s(&dir.join("new.NPY"))), false).unwrap(), dir.join("new.NPY"));
        let old = dir.join("old.npy");
        std::fs::write(&old, "x").unwrap();
        assert!(export_path(&s(&old), false).unwrap_err().contains("overwrite: true"));
        assert_eq!(export_path(&s(&old), true).unwrap(), old);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
