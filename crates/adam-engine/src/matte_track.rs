//! The Matte node's tracking without a window: what the panel's Track buttons do, for the agent
//! tools (`matte_click`, `matte_track`…) and gear-comp (`--track-mattes`). The node's input is
//! rendered at each frame, handed to the model (`adam_matte::track::compute`, the code the
//! panel's thread runs) and the matte stored in the object's `.gcmatte` file, frame by frame.
//!
//! The panel shares these pieces with it: the run's segments, the frame read for the model, the
//! clicks at that size and the result stored, so a shot tracked here or in the window gives the
//! same files. The model is made at the first run and kept by the engine, with one memory per
//! object, as the panel's thread keeps it.

use crate::matte::read_level_for;
use crate::{EdgeMaps, Engine, MatteObject, MatteParams, NodeKind};
use adam_matte::track::{compute, Answer, Computed, Frame, Job, Oid, Op, Segmenter};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// A revision never given before (not even by an undone state, nor in an earlier session):
/// the node's images are never taken from the cache of another content.
pub fn next_rev() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static REV: AtomicU64 = AtomicU64::new(0);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
    REV.fetch_max(now, Ordering::Relaxed);
    REV.fetch_add(1, Ordering::Relaxed) + 1
}

/// An object's matte file beside its scene (the first object's keeps the node's name).
pub fn file_name(name: &str, uid: u64, object: u32) -> String {
    let name: String = name.chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
    match object {
        0 => format!("mattes/{name}_{uid:016x}.gcmatte"),
        o => format!("mattes/{name}_{uid:016x}_{o}.gcmatte"),
    }
}

fn params(e: &Engine, id: usize) -> Option<&MatteParams> {
    match &e.graph.get(id)?.kind {
        NodeKind::Matte(mp) => Some(mp),
        _ => None,
    }
}

fn params_mut(e: &mut Engine, id: usize) -> Option<&mut MatteParams> {
    match &mut e.graph.get_mut(id)?.kind {
        NodeKind::Matte(mp) => Some(mp),
        _ => None,
    }
}

/// Which frames a run computes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Direction {
    /// From the frame after `from` to the end of the shot.
    Forward,
    /// From the frame before `from` back to the start of the shot.
    Backward,
    /// The whole shot: from the first key frame forward, then from it backward.
    #[default]
    All,
    /// Only the frames with clicks.
    Keys,
}

impl Direction {
    pub fn name(self) -> &'static str {
        match self {
            Direction::Forward => "forward",
            Direction::Backward => "backward",
            Direction::All => "all",
            Direction::Keys => "keys",
        }
    }
}

/// The segments a run follows one after the other, (from, to, step): `from` is the frame shown,
/// `k0` the first key frame, `first`..`last` the shot. Empty ones are left out, and none starts
/// outside the shot (a click or a frame far from it would otherwise track every frame between).
pub fn segments(dir: Direction, from: i32, k0: i32, first: i32, last: i32) -> VecDeque<(i32, i32, i32)> {
    let mut segs = VecDeque::new();
    let up = |f: i32| (f.saturating_add(1).max(first), last, 1);
    let down = |f: i32| (f.saturating_sub(1).min(last), first, -1);
    match dir {
        Direction::Forward => segs.push_back(up(from)),
        Direction::Backward => segs.push_back(down(from)),
        Direction::All => {
            segs.push_back(up(k0));
            segs.push_back(down(k0));
        }
        Direction::Keys => {}
    }
    segs.retain(|&(a, b, d)| (d > 0 && a <= b) || (d < 0 && a >= b));
    segs
}

/// The node's input at `frame` (the engine goes to that frame), read for the model: the model
/// looks at 1024² and the matte is at most MATTE_LONG long, so a large frame is read at a
/// smaller level of the pyramid.
pub fn read_frame(e: &mut Engine, input: usize, frame: i32) -> Frame {
    if e.graph.frame != frame {
        e.set_frame(frame);
    }
    let (w, h) = e.graph.size(input, &e.sources);
    let level = read_level_for(w, h, adam_matte::image::MATTE_LONG as u32);
    let t0 = Instant::now();
    let (rw, rh, px) = e.read_level(input, level);
    if std::env::var_os("GEAR_COMP_MATTE_DEBUG").is_some() {
        let lit = px.iter().filter(|p| p[0] != 0.0 || p[1] != 0.0).count();
        eprintln!("matte: frame {frame} level {level} {rw}x{rh} read in {:?}, {lit} non-black pixels", t0.elapsed());
    }
    (rw as usize, rh as usize, Arc::new(px))
}

/// Clicks as the node keeps them (full-resolution pixels of `full`, y up) at the size `read` the
/// frame was read at (y down), as the model takes them.
pub fn clicks_at(points: &[[f32; 3]], full: (u32, u32), read: (usize, usize)) -> Vec<[f32; 3]> {
    let (sx, sy) = (read.0 as f32 / full.0.max(1) as f32, read.1 as f32 / full.1.max(1) as f32);
    let hf = full.1 as f32;
    points.iter().map(|q| [q[0] * sx, (hf - q[1]) * sy, q[2]]).collect()
}

/// The fingerprint of what an object's mattes are computed from: its clicks, the node's model
/// and the object's sky and part settings. A matte kept with another fingerprint
/// (`matte::Store::clicks`) was computed from other clicks: outdated. FNV-1a, the same in every
/// build and on every computer.
pub fn clicks_fingerprint(model: &str, ob: &MatteObject) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bytes: &[u8]| {
        for &x in bytes {
            h ^= x as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    eat(model.as_bytes());
    eat(&[0, ob.sky as u8]);
    eat(&ob.part.to_le_bytes());
    for (f, pts) in &ob.keys {
        eat(&f.to_le_bytes());
        eat(&(pts.len() as u32).to_le_bytes());
        for v in pts.iter().flatten() {
            eat(&v.to_bits().to_le_bytes());
        }
    }
    h
}

/// Stores frame `frame` of object `object` of Matte node `id`: the object's file named when it
/// has none (beside the scene; in the data folder for a scene never saved), the matte and its
/// edge maps kept with `clicks`, the fingerprint (`clicks_fingerprint`) of the clicks the job
/// was made from (taken when it was sent: the clicks may have changed while it was computed,
/// the matte then is outdated), the model's confidence noted. Returns the file to write once
/// the work stops; None when the node or the object is gone.
pub fn store(e: &mut Engine, id: usize, object: u32, frame: i32, c: &Computed, clicks: u64) -> Option<PathBuf> {
    let (uid, name) = e.graph.get(id).map(|n| (n.uid, n.name.clone()))?;
    let named = !params(e, id)?.object(object)?.file.is_empty();
    if !named {
        let file = match e.scene_dir() {
            Some(_) => file_name(&name, uid, object),
            None => adam_core::platform::data_dir().join("mattes").join(format!("{uid:016x}_{object}.gcmatte")).display().to_string(),
        };
        params_mut(e, id)?.object_mut(object)?.file = file;
    }
    let file = params(e, id)?.object(object)?.file.clone();
    let path = e.matte_path(&file);
    e.mattes.set(&path, frame, c.w as u32, c.h as u32, &c.alpha, Some(&EdgeMaps { cw: c.cw as u32, ch: c.ch as u32, colours: &c.colours, mixed: &c.mixed }));
    e.mattes.set_clicks(&path, frame, clicks);
    let mp = params_mut(e, id)?;
    mp.rev = next_rev();
    if let Some(o) = mp.object_mut(object) {
        o.ai_edges.remove(&frame);
        match c.confidence {
            Some(v) => o.confidence.insert(frame, (v * 1000.0).round() / 1000.0),
            None => o.confidence.remove(&frame),
        };
    }
    Some(path)
}

/// Makes what computes the mattes of the runs without a window.
pub type SegmenterFactory = fn() -> Box<dyn Segmenter>;

static FACTORY: std::sync::RwLock<Option<SegmenterFactory>> = std::sync::RwLock::new(None);

/// What computes the mattes of the runs without a window from now on: the model
/// (`adam_matte::track::ModelSegmenter`, provided by Gear Comp),
/// a stand-in (tests: `adam_matte::track::DiscSegmenter`), or nothing with None.
/// Engines that already made theirs keep it.
pub fn set_segmenter_factory(f: Option<SegmenterFactory>) {
    *FACTORY.write().unwrap_or_else(|e| e.into_inner()) = f;
}

/// `set_segmenter_factory(Some(f))` unless one is set already (a test's stand-in stays).
pub fn default_segmenter_factory(f: SegmenterFactory) {
    let mut w = FACTORY.write().unwrap_or_else(|e| e.into_inner());
    if w.is_none() {
        *w = Some(f);
    }
}

/// Without a factory: every matte refused, saying why.
struct NoModel;

impl Segmenter for NoModel {
    fn segment(&mut self, _: &Job, _: &adam_matte::Prepared) -> anyhow::Result<Answer> {
        anyhow::bail!("this program does not run the Matte model (use gear-comp with --agent or --track-mattes)")
    }
}

fn new_segmenter() -> Box<dyn Segmenter> {
    match *FACTORY.read().unwrap_or_else(|e| e.into_inner()) {
        Some(f) => f(),
        None => Box::new(NoModel),
    }
}

/// The clicks per frame the model was given for each object (and model).
type Known = HashMap<(Oid, String), BTreeMap<i32, Vec<[f32; 3]>>>;

/// The engine's own tracking: the model (made at the first run), the clicks it has as keys,
/// what the last run did (matte_status), and the display view it gave the model.
#[derive(Default)]
pub struct Tracking {
    segmenter: Option<Box<dyn Segmenter>>,
    known: Known,
    last: Option<Value>,
    /// The display and view the model's pictures go through (`set_view`): None until a run set
    /// it, Some(None) without an ACES view.
    view: Option<Option<(String, String)>>,
    /// The view of the program left alone (`keep_view`).
    keep_view: bool,
}

impl Tracking {
    /// Leaves the view the model's pictures go through as the program set it (the window's own,
    /// or none: plain sRGB) instead of the OCIO view without a window (see `matte_track`).
    pub fn keep_view(&mut self, keep: bool) {
        self.keep_view = keep;
    }

    /// Uses `s` to compute the mattes (instead of the model, or of the factory's).
    pub fn set_segmenter(&mut self, s: Box<dyn Segmenter>) {
        self.segmenter = Some(s);
        self.known.clear();
    }

    /// The model let go (another one needs the card's memory): made again at the next run.
    pub fn unload(&mut self) {
        if let Some(s) = &mut self.segmenter {
            s.unload();
        }
        self.known.clear();
    }

    /// Forgets object `object` of node `uid` (every object with None): its clicks are taken as
    /// new at the next run.
    fn forget(&mut self, uid: u64, object: Option<u32>) {
        if let Some(s) = &mut self.segmenter {
            s.forget(uid, object);
        }
        self.known.retain(|k, _| k.0 .0 != uid || object.is_some_and(|o| k.0 .1 != o));
    }
}

/// What a render computes of the Matte nodes (`Engine::matte_needs`): each with the frames it
/// is computed at, and those behind a time node with animated settings (frames not known before
/// the render), each with that node's name.
#[derive(Clone, Debug, Default)]
pub struct MatteNeeds {
    pub frames: BTreeMap<usize, BTreeSet<i32>>,
    pub unknown: BTreeMap<usize, String>,
}

/// A run asked for: the object (every object with clicks when None), the frames, where it starts.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrackRequest {
    pub object: Option<u32>,
    pub direction: Direction,
    /// Forward / backward from this frame (default: the current frame).
    pub from: Option<i32>,
    /// The shot's first and last frames (default: the range of what the node reads).
    pub first: Option<i32>,
    pub last: Option<i32>,
}

impl TrackRequest {
    /// From the arguments of `matte_track`.
    pub fn from_args(a: &Value) -> Result<TrackRequest, String> {
        let direction = match a.get("direction").and_then(Value::as_str).unwrap_or("all") {
            "forward" => Direction::Forward,
            "backward" => Direction::Backward,
            "all" => Direction::All,
            "keys" => Direction::Keys,
            other => return Err(format!("unknown direction “{other}” (forward, backward, all, keys)")),
        };
        Ok(TrackRequest { object: object_arg(a)?, direction, from: crate::agent::frame_arg(a, "from")?, first: crate::agent::frame_arg(a, "first")?, last: crate::agent::frame_arg(a, "last")? })
    }
}

fn object_arg(a: &Value) -> Result<Option<u32>, String> {
    match a.get("object") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_u64().and_then(|o| u32::try_from(o).ok()).map(Some).ok_or_else(|| format!("“object” must be an object id (it is {v})")),
    }
}

/// What a run of a Matte node does.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub uid: u64,
    pub input: usize,
    pub model: String,
    /// The objects followed (those with clicks).
    pub objects: Vec<u32>,
    pub segs: VecDeque<(i32, i32, i32)>,
    /// The shot's first and last frames (None: only the key frames, without a sequence).
    pub range: Option<(i32, i32)>,
}

impl Plan {
    /// The shot's length, as the model's memory takes it.
    pub fn frames(&self) -> usize {
        self.range.map_or(1, |(a, b)| (b as i64 - a as i64 + 1).max(1) as usize)
    }

    /// Frames the segments hold.
    pub fn len(&self) -> usize {
        self.segs.iter().map(|(a, b, _)| (*b as i64 - *a as i64).unsigned_abs() as usize + 1).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.segs.is_empty()
    }
}

/// What a run of Matte node `id` does, checked: `shot` is the shot's range when the caller has
/// one (the window's timeline; None: the range of what the node reads, else the scene's).
pub fn plan(e: &mut Engine, id: usize, req: &TrackRequest, shot: Option<(i32, i32)>) -> Result<Plan, String> {
    let node = e.graph.get(id).ok_or_else(|| format!("no node {id}"))?;
    let NodeKind::Matte(mp) = &node.kind else { return Err(format!("node {id} is not a Matte node")) };
    let uid = node.uid;
    let input = node.inputs.first().copied().flatten().ok_or("Connect an image to the Matte node.")?;
    if let Some(o) = req.object {
        let ob = mp.object(o).ok_or_else(|| format!("the Matte node has no object {o} (node_details lists its objects)"))?;
        if ob.keys.is_empty() {
            return Err(format!("object {o} has no click: matte_click first"));
        }
    }
    let objects: Vec<u32> = mp.objects.iter().filter(|o| !o.keys.is_empty() && req.object.is_none_or(|x| o.id == x)).map(|o| o.id).collect();
    let Some(k0) = mp.objects.iter().filter(|o| objects.contains(&o.id)).flat_map(|o| o.keys.keys().copied()).min() else {
        return Err("Click on the object in the viewer first (or matte_click).".into());
    };
    let model = mp.model.clone();
    let shot = shot.or_else(|| e.frame_range_of(id)).or_else(|| e.frame_range());
    let range = match (req.first.or(shot.map(|r| r.0)), req.last.or(shot.map(|r| r.1))) {
        (Some(a), Some(b)) if a <= b => Some((a, b)),
        (Some(a), Some(b)) => return Err(format!("first ({a}) is after last ({b})")),
        _ => None,
    };
    let segs = match range {
        Some((first, last)) => segments(req.direction, req.from.unwrap_or(e.graph.frame), k0, first, last),
        None if req.direction == Direction::Keys => VecDeque::new(),
        None => return Err("Tracking needs a sequence or a video (or give first and last)".into()),
    };
    Ok(Plan { uid, input, model, objects, segs, range })
}

/// What a run did so far.
#[derive(Default)]
struct Done {
    keys: BTreeSet<i32>,
    followed: usize,
    frames: BTreeSet<i32>,
    files: BTreeSet<PathBuf>,
}

impl Engine {
    /// Tracks Matte node `id` as asked, frame by frame, blocking until it ends: the key frames
    /// whose clicks the model does not have yet first (all of them with `Keys`), then the
    /// segments. `progress` gets the frames followed, the frames to follow and the frame. The
    /// files are written as it goes and at the end, also when it fails (what was computed stays).
    /// The engine is back at its frame afterwards.
    pub fn matte_track(&mut self, id: usize, req: &TrackRequest, progress: &mut dyn FnMut(usize, usize, i32)) -> Result<Value, String> {
        let p = plan(self, id, req, None)?;
        self.matte_view();
        let (t0, frame0) = (Instant::now(), self.graph.frame);
        let mut seg = self.matte_tracking.segmenter.take().unwrap_or_else(new_segmenter);
        let mut done = Done::default();
        let r = self.matte_run(id, &p, req.direction == Direction::Keys, seg.as_mut(), &mut done, progress);
        self.matte_tracking.segmenter = Some(seg);
        if self.graph.frame != frame0 {
            self.set_frame(frame0);
        }
        let saved: Vec<String> = done.files.iter().filter_map(|f| self.mattes.save(f).err().map(|err| format!("{}: {err}", f.display()))).collect();
        self.graph.rehash(&self.sources);
        let files: Vec<String> = done.files.iter().map(|f| f.display().to_string()).collect();
        let doubtful: Vec<i32> = params(self, id).map(|mp| mp.followed().into_iter().filter(|(_, d)| *d).map(|(f, _)| f).collect()).unwrap_or_default();
        let mut report = json!({
            "node": id,
            "objects": p.objects,
            "direction": req.direction.name(),
            "range": p.range.map(|(a, b)| [a, b]),
            "keys": done.keys,
            "frames_followed": done.followed,
            "frames": done.frames,
            "files": files,
            "doubtful": doubtful,
            "seconds": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        });
        let err = match (r, saved.is_empty()) {
            (Ok(()), true) => None,
            (Ok(()), false) => Some(format!("matte file not written: {}", saved.join("; "))),
            (Err(e), _) => Some(e),
        };
        report["ok"] = json!(err.is_none());
        if let Some(e) = &err {
            report["error"] = json!(e);
            // the model forgets the node and takes every key again at the next run
            self.matte_tracking.forget(p.uid, None);
        }
        self.matte_tracking.last = Some(report.clone());
        match err {
            None => Ok(report),
            Some(e) => Err(format!("{e} ({} frame(s) computed before it, kept in their files)", done.frames.len())),
        }
    }

    fn matte_run(&mut self, id: usize, p: &Plan, all_keys: bool, seg: &mut dyn Segmenter, done: &mut Done, progress: &mut dyn FnMut(usize, usize, i32)) -> Result<(), String> {
        let mp = params(self, id).cloned().ok_or("the Matte node is gone")?;
        // the frame read last, for every object of that frame
        let mut last: Option<(i32, Frame)> = None;
        let mut read = |e: &mut Engine, f: i32| -> Frame {
            match &last {
                Some((k, img)) if *k == f => img.clone(),
                _ => {
                    let img = read_frame(e, p.input, f);
                    last = Some((f, img.clone()));
                    img
                }
            }
        };
        // the clicks the model does not have yet, as the panel sends them: frames clicked or
        // changed since its last run, frames whose clicks were removed dropped from its memory;
        // an object it does not know for sure (new to it, its last run failed, or every key
        // asked again) forgotten first, then given every key frame: no removed click stays
        let mut clicks: Vec<(u32, i32, Vec<[f32; 3]>)> = Vec::new();
        for &o in &p.objects {
            let Some(ob) = mp.object(o) else { continue };
            let k = ((p.uid, o), p.model.clone());
            match self.matte_tracking.known.get(&k) {
                Some(old) if !all_keys => {
                    for f in old.keys().filter(|f| !ob.keys.contains_key(f)) {
                        seg.drop_key((p.uid, o), &p.model, *f);
                    }
                    clicks.extend(ob.keys.iter().filter(|(f, pts)| old.get(f) != Some(pts)).map(|(f, pts)| (o, *f, pts.clone())));
                }
                _ => {
                    seg.forget(p.uid, Some(o));
                    clicks.extend(ob.keys.iter().map(|(f, pts)| (o, *f, pts.clone())));
                }
            }
            self.matte_tracking.known.insert(k, ob.keys.clone());
        }
        // what the mattes of this run come from (the clicks do not change during it)
        let prints: HashMap<u32, u64> = mp.objects.iter().map(|o| (o.id, clicks_fingerprint(&mp.model, o))).collect();
        // one frame read for every object clicked on it
        clicks.sort_by_key(|c| c.1);
        for (o, f, pts) in clicks {
            let Some(ob) = mp.object(o) else { continue };
            let img = read(self, f);
            if img.0 == 0 || img.1 == 0 {
                return Err(format!("frame {f}: the Matte node's input has no image"));
            }
            let full = self.graph.size(p.input, &self.sources);
            let op = Op::Click(clicks_at(&pts, full, (img.0, img.1)));
            let job = Job { oid: (p.uid, o), model: p.model.clone(), frames: p.frames(), frame: f, op, img, sky: ob.sky, part: ob.part };
            let c = compute(seg, job).map_err(|e| format!("frame {f}: {e}"))?;
            if let Some(path) = store(self, id, o, f, &c, prints[&o]) {
                done.files.insert(path);
            }
            done.keys.insert(f);
            done.frames.insert(f);
        }
        let total = p.len();
        for &(a, b, d) in &p.segs {
            let mut f = a;
            while (d > 0 && f <= b) || (d < 0 && f >= b) {
                let img = read(self, f);
                if img.0 == 0 || img.1 == 0 {
                    return Err(format!("frame {f}: the Matte node's input has no image"));
                }
                for &o in &p.objects {
                    let Some(ob) = mp.object(o) else { continue };
                    let job = Job { oid: (p.uid, o), model: p.model.clone(), frames: p.frames(), frame: f, op: Op::Follow { reverse: d < 0 }, img: img.clone(), sky: ob.sky, part: ob.part };
                    let c = compute(seg, job).map_err(|e| format!("frame {f}: {e}"))?;
                    if let Some(path) = store(self, id, o, f, &c, prints[&o]) {
                        done.files.insert(path);
                    }
                }
                done.frames.insert(f);
                done.followed += 1;
                progress(done.followed, total, f);
                // written every 25 frames of a long run (a crash loses little)
                if done.followed.is_multiple_of(25) {
                    for path in &done.files {
                        self.mattes.save(path).map_err(|err| format!("matte file not written ({}): {err}", path.display()))?;
                    }
                }
                f += d;
            }
        }
        Ok(())
    }

    /// The model is shown the frames as Gear Comp's window shows them by default (its
    /// `bake_lut`): through the OCIO view when it is an ACES one (`display_referred_space`), the
    /// viewer's display and view when the window gave them (`viewer_ocio`), else the OCIO
    /// config's default ones; without an ACES view or an OCIO config, plain sRGB, as the window.
    /// Only without the window: there its own panel run tracks, with the view the window sets.
    fn matte_view(&mut self) {
        if self.matte_tracking.keep_view {
            return;
        }
        let ocio = adam_ocio::open_default(None).ok();
        let dv = self.viewer_ocio.clone().filter(|(d, _)| !d.is_empty()).or_else(|| ocio.as_ref().map(|o| o.default_display_view()));
        let dv = dv.filter(|(d, v)| crate::display_referred_space(d, v).is_some());
        if self.matte_tracking.view.as_ref() == Some(&dv) {
            return;
        }
        let lut = dv.as_ref().and_then(|(d, v)| {
            let lut = ocio.as_ref()?.bake(d, v, 65).map_err(|e| eprintln!("Matte: view {d} / {v} not baked ({e}): plain sRGB")).ok()?;
            adam_matte::image::ViewLut::new(lut.size as usize, &lut.data, adam_ocio::SHAPER_LO, adam_ocio::SHAPER_HI)
        });
        adam_matte::image::set_view(lut);
        self.matte_tracking.view = Some(dv);
    }

    /// The Matte nodes node `top` (a Write) computes when rendered at `frames`, each with the
    /// frames it is computed at: followed up its active inputs (`Graph::active_inputs`) and through the
    /// time nodes (TimeOffset, FrameHold, FrameRange, Retime, TemporalSmooth, VectorGenerator) as
    /// the render asks them, so a Matte node above a TimeOffset has its own frames, not the
    /// Write's. Behind a time node whose settings are animated (of a TemporalSmooth: its number of
    /// frames, the only one that changes which it reads) the frames are not known before the
    /// render: those Matte nodes are in `unknown`, with that node's name.
    pub fn matte_needs(&mut self, top: usize, frames: &[i32]) -> MatteNeeds {
        let mut out = MatteNeeds::default();
        let mut seen: HashSet<(usize, i32)> = HashSet::new();
        let mut stack: Vec<(usize, i32)> = frames.iter().map(|&f| (top, f)).collect();
        while let Some((i, f)) = stack.pop() {
            if !seen.insert((i, f)) {
                continue;
            }
            let Some(node) = self.graph.get(i) else { continue };
            if !node.disabled && matches!(node.kind, NodeKind::Matte(_)) {
                out.frames.entry(i).or_default().insert(f);
            }
            // the settings that change the frames read
            let which = match &node.kind {
                NodeKind::TimeOffset { .. } | NodeKind::FrameHold(_) | NodeKind::FrameRange(_) | NodeKind::Retime(_) | NodeKind::VectorGenerator(_) => Some("/kind/"),
                NodeKind::TemporalSmooth(_) => Some("/kind/TemporalSmooth/radius"),
                _ => None,
            };
            let moving = which.is_some_and(|w| node.anim.iter().any(|(k, c)| k.starts_with(w) && (!c.keys.is_empty() || c.has_expr())));
            if moving && !node.disabled {
                let name = node.name.clone();
                // every Matte node it reads, whatever the frame
                let mut up = self.graph.active_inputs(i);
                let mut met = HashSet::new();
                while let Some(j) = up.pop() {
                    if !met.insert(j) {
                        continue;
                    }
                    if self.graph.get(j).is_some_and(|n| !n.disabled && matches!(n.kind, NodeKind::Matte(_))) {
                        out.unknown.entry(j).or_insert_with(|| name.clone());
                    }
                    up.extend(self.graph.active_inputs(j));
                }
                continue;
            }
            // TemporalSmooth: its image at every frame it averages, its mask at this one only
            if let (false, NodeKind::TemporalSmooth(tp)) = (node.disabled, &node.kind) {
                let (tp, inputs) = (tp.clone(), node.inputs.clone());
                stack.extend(inputs.iter().flatten().map(|&j| (j, f)));
                if let Some(&Some(j)) = inputs.first() {
                    stack.extend(self.ts_neighbours(&tp, j, f).into_iter().map(|g| (j, g)));
                }
                continue;
            }
            let mut hold_first = false;
            let asked: Vec<i32> = match &node.kind {
                _ if node.disabled => vec![f],
                NodeKind::TimeOffset { offset } => vec![f.saturating_sub(*offset)],
                NodeKind::FrameHold(fp) if fp.first_of_input => {
                    hold_first = true;
                    Vec::new()
                }
                NodeKind::FrameHold(fp) => vec![fp.source_frame(f, None)],
                NodeKind::FrameRange(rp) => rp.source_frame(f).into_iter().collect(),
                NodeKind::Retime(rp) => {
                    let t = rp.source_time(f);
                    let held = |x: f64| if x.is_finite() { x.clamp(i32::MIN as f64, i32::MAX as f64) as i32 } else { f };
                    vec![held(t.floor()), held(t.ceil())]
                }
                NodeKind::VectorGenerator(_) => vec![f.saturating_sub(1), f, f.saturating_add(1)],
                _ => vec![f],
            };
            let inputs = self.graph.active_inputs(i);
            if hold_first {
                let first = inputs.first().and_then(|&j| self.frame_range_of(j)).map(|r| r.0);
                if let Some(NodeKind::FrameHold(fp)) = self.graph.get(i).map(|n| &n.kind) {
                    let g = fp.source_frame(f, first);
                    stack.extend(inputs.iter().map(|&j| (j, g)));
                }
                continue;
            }
            for j in inputs {
                stack.extend(asked.iter().map(|&g| (j, g)));
            }
        }
        out
    }

    /// `ids` (Matte nodes) in the order they are to be tracked: a node after every one it reads,
    /// so a Matte node fed by another one sees that one's mattes.
    pub fn matte_order(&self, ids: impl IntoIterator<Item = usize>) -> Vec<usize> {
        let ids: Vec<usize> = ids.into_iter().collect();
        let set: HashSet<usize> = ids.iter().copied().collect();
        let mut v: Vec<(usize, usize)> = ids.iter().map(|&i| (crate::agent::upstream(&self.graph, i).into_iter().filter(|j| *j != i && set.contains(j)).count(), i)).collect();
        v.sort();
        v.into_iter().map(|(_, i)| i).collect()
    }

    /// The objects with clicks of Matte node `id` whose file lacks some of `frames`, each with
    /// those frames (an object without a file yet lacks them all; a matte computed from other
    /// clicks than the object's, `clicks_fingerprint`, is outdated: lacking). Objects whose file
    /// has every frame, from their clicks, are not listed: nothing to track for them. An object whose scene does not name its
    /// file (tracked without a window and the scene not saved since) takes the file its node
    /// would have beside the scene, when it is there.
    pub fn matte_missing_objects(&mut self, id: usize, frames: &[i32]) -> Vec<(u32, Vec<i32>)> {
        let Some((uid, name)) = self.graph.get(id).map(|n| (n.uid, n.name.clone())) else { return Vec::new() };
        let Some(dir) = self.scene_dir() else { return Vec::new() };
        if let Some(mp) = params_mut(self, id) {
            for o in mp.objects.iter_mut().filter(|o| o.file.is_empty() && !o.keys.is_empty()) {
                let f = file_name(&name, uid, o.id);
                if dir.join(&f).is_file() {
                    o.file = f;
                }
            }
        }
        let files: Vec<(u32, Option<PathBuf>, u64)> = params(self, id)
            .map(|mp| mp.objects.iter().filter(|o| !o.keys.is_empty()).map(|o| (o.id, (!o.file.is_empty()).then(|| self.matte_path(&o.file)), clicks_fingerprint(&mp.model, o))).collect())
            .unwrap_or_default();
        let mut out = Vec::new();
        for (o, f, fp) in files {
            // a matte is there when its file has it, computed from these clicks (or from clicks
            // not recorded: a file written before they were)
            let missing: Vec<i32> = match f {
                Some(p) => {
                    let have: HashSet<i32> = self.mattes.frames(&p).into_iter().collect();
                    let frames: BTreeSet<i32> = frames.iter().copied().collect();
                    frames.into_iter().filter(|k| !have.contains(k) || self.mattes.clicks(&p, *k).is_some_and(|c| c != fp)).collect()
                }
                None => frames.iter().copied().collect::<BTreeSet<i32>>().into_iter().collect(),
            };
            if !missing.is_empty() {
                out.push((o, missing));
            }
        }
        out
    }

    /// The engine's tracking (its model and what it remembers).
    pub fn matte_tracking_mut(&mut self) -> &mut Tracking {
        &mut self.matte_tracking
    }
}

/// `matte_click`: a click on a frame of an object (positions in full-resolution pixels, y down,
/// as the other tools; the node keeps them y up).
pub(crate) fn tool_click(e: &mut Engine, a: &Value) -> Result<Value, String> {
    let id = crate::agent::arg_id(a, "id")?;
    let frame = crate::agent::frame_arg(a, "frame")?.ok_or("missing argument “frame”")?;
    let num = |k: &str| a.get(k).and_then(Value::as_f64).filter(|v| v.is_finite()).ok_or_else(|| format!("missing argument “{k}” (a number of full-resolution pixels)"));
    let (x, y) = (num("x")? as f32, num("y")? as f32);
    let positive = match a.get("positive") {
        None | Some(Value::Null) => true,
        Some(v) => v.as_bool().ok_or("“positive” must be true (the object) or false (not it)")?,
    };
    let object = object_arg(a)?;
    let node = e.graph.get(id).ok_or_else(|| format!("no node {id}"))?;
    if !matches!(node.kind, NodeKind::Matte(_)) {
        return Err(format!("node {id} is not a Matte node"));
    }
    let (w, h) = match node.inputs.first().copied().flatten() {
        Some(i) => e.graph.size(i, &e.sources),
        None => e.graph.size(id, &e.sources),
    };
    if !(0.0..=w as f32).contains(&x) || !(0.0..=h as f32).contains(&y) {
        return Err(format!("({x}, {y}) is outside the image (0..{w} × 0..{h}, y down)"));
    }
    let mp = params_mut(e, id).ok_or("not a Matte node")?;
    let o = match object {
        Some(o) => mp.object(o).map(|ob| ob.id).ok_or_else(|| format!("the Matte node has no object {o} (matte_add_object makes one)"))?,
        None => match mp.objects.last() {
            Some(ob) => ob.id,
            None if positive => mp.add_object().id,
            None => return Err("the first click of an object says where it is: positive".into()),
        },
    };
    let ob = mp.object_mut(o).expect("object found");
    ob.keys.entry(frame).or_default().push([x, h as f32 - y, if positive { 1.0 } else { 0.0 }]);
    let clicks: Vec<Value> = ob.keys[&frame].iter().map(|q| json!({"x": q[0], "y": h as f32 - q[1], "positive": q[2] > 0.5})).collect();
    Ok(json!({
        "ok": true,
        "object": o,
        "frame": frame,
        "clicks": clicks,
        "note": "in Gear Comp's window the frame's matte is computed at once (matte_status); without a window matte_track computes it, with direction keys for the clicked frames only",
    }))
}

/// `matte_add_object`: a new object, without clicks yet.
pub(crate) fn tool_add_object(e: &mut Engine, a: &Value) -> Result<Value, String> {
    let id = crate::agent::arg_id(a, "id")?;
    let mp = params_mut(e, id).ok_or_else(|| format!("node {id} is not a Matte node"))?;
    let o = mp.add_object().id;
    Ok(json!({"ok": true, "object": o, "objects": mp.objects.iter().map(|o| o.id).collect::<Vec<_>>()}))
}

/// `matte_clear`: clicks of a frame (an object's, or every object's), an object, or everything;
/// the mattes of what is removed go with it.
pub(crate) fn tool_clear(e: &mut Engine, a: &Value) -> Result<Value, String> {
    let id = crate::agent::arg_id(a, "id")?;
    let object = object_arg(a)?;
    let frame = crate::agent::frame_arg(a, "frame")?;
    let uid = e.graph.get(id).map(|n| n.uid).ok_or_else(|| format!("no node {id}"))?;
    let mp = params(e, id).ok_or_else(|| format!("node {id} is not a Matte node"))?;
    if let Some(o) = object.filter(|o| mp.object(*o).is_none()) {
        return Err(format!("the Matte node has no object {o}"));
    }
    let chosen = |o: u32| object.is_none_or(|x| x == o);
    // (object, file, frames whose clicks go)
    let mut removed_clicks = 0;
    let mut gone_objects = Vec::new();
    let mut cleared: Vec<(String, Option<i32>)> = Vec::new();
    let mp = params_mut(e, id).expect("a Matte node");
    match frame {
        Some(f) => {
            for ob in mp.objects.iter_mut().filter(|o| chosen(o.id)) {
                if let Some(pts) = ob.keys.remove(&f) {
                    removed_clicks += pts.len();
                    ob.ai_edges.remove(&f);
                    if !ob.file.is_empty() {
                        cleared.push((ob.file.clone(), Some(f)));
                    }
                }
            }
        }
        None => {
            for ob in mp.objects.iter().filter(|o| chosen(o.id)) {
                removed_clicks += ob.keys.values().map(Vec::len).sum::<usize>();
                gone_objects.push(ob.id);
                if !ob.file.is_empty() {
                    cleared.push((ob.file.clone(), None));
                }
            }
            mp.objects.retain(|o| !chosen(o.id));
        }
    }
    mp.rev = next_rev();
    let left: Vec<u32> = mp.objects.iter().map(|o| o.id).collect();
    for (file, f) in cleared {
        let path = e.matte_path(&file);
        match f {
            Some(f) => e.mattes.clear(&path, f..=f),
            None => e.mattes.clear(&path, ..),
        }
        e.mattes.save(&path).map_err(|err| format!("matte file not written ({}): {err}", path.display()))?;
    }
    for &o in &gone_objects {
        e.matte_tracking.forget(uid, Some(o));
    }
    Ok(json!({"ok": true, "removed_clicks": removed_clicks, "removed_objects": gone_objects, "objects": left}))
}

/// `matte_track` without a window: blocks until the run ends.
pub(crate) fn tool_track(e: &mut Engine, a: &Value) -> Result<Value, String> {
    let id = crate::agent::arg_id(a, "id")?;
    let req = TrackRequest::from_args(a)?;
    e.matte_track(id, &req, &mut |_, _, _| {})
}

/// `matte_status` without a window: nothing runs between calls; the last run's report.
pub(crate) fn tool_status(e: &Engine) -> Value {
    json!({"running": false, "last": e.matte_tracking.last})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_follow_the_buttons() {
        assert_eq!(segments(Direction::Forward, 5, 3, 1, 10), VecDeque::from([(6, 10, 1)]));
        assert_eq!(segments(Direction::Backward, 5, 3, 1, 10), VecDeque::from([(4, 1, -1)]));
        assert_eq!(segments(Direction::All, 5, 3, 1, 10), VecDeque::from([(4, 10, 1), (2, 1, -1)]));
        assert_eq!(segments(Direction::All, 5, 1, 1, 10), VecDeque::from([(2, 10, 1)]));
        assert!(segments(Direction::Forward, 10, 3, 1, 10).is_empty());
        assert!(segments(Direction::Keys, 5, 3, 1, 10).is_empty());
        // a key or a frame outside the shot: only the shot's frames
        assert_eq!(segments(Direction::All, 5, 100_000, 1, 10), VecDeque::from([(10, 1, -1)]));
        assert_eq!(segments(Direction::Backward, 100_000, 3, 1, 10), VecDeque::from([(10, 1, -1)]));
        assert_eq!(segments(Direction::Forward, -50_000, 3, 1, 10), VecDeque::from([(1, 10, 1)]));
        assert!(segments(Direction::Forward, 100_000, 3, 1, 10).is_empty());
    }

    #[test]
    fn clicks_go_down_at_the_read_size() {
        // a 4000 × 2000 frame read at half size: (1000, 500 up) is (500, 750 down)
        assert_eq!(clicks_at(&[[1000.0, 500.0, 1.0]], (4000, 2000), (2000, 1000)), vec![[500.0, 750.0, 1.0]]);
    }

    #[test]
    fn requests_from_the_arguments() {
        let r = TrackRequest::from_args(&json!({"id": 3, "object": 1, "direction": "backward", "from": 20, "first": 1.0, "last": 40})).unwrap();
        assert_eq!(r, TrackRequest { object: Some(1), direction: Direction::Backward, from: Some(20), first: Some(1), last: Some(40) });
        assert_eq!(TrackRequest::from_args(&json!({"id": 3})).unwrap().direction, Direction::All);
        assert!(TrackRequest::from_args(&json!({"direction": "sideways"})).unwrap_err().contains("forward, backward, all, keys"));
        assert!(TrackRequest::from_args(&json!({"object": -1})).unwrap_err().contains("object"));
    }

    #[test]
    fn file_names_keep_the_node_name() {
        assert_eq!(file_name("Matte 1", 0xab, 0), "mattes/Matte_1_00000000000000ab.gcmatte");
        assert_eq!(file_name("Matte 1", 0xab, 2), "mattes/Matte_1_00000000000000ab_2.gcmatte");
    }
}
