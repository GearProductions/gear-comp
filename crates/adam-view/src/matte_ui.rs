//! Matte node: its panel, its clicks in the viewer and the model working in the background.
//!
//! The node holds objects, each with its clicks (key frames), its mattes and its own edge
//! settings; the node's matte is their union. Whenever an object's clicks change, the frame's
//! matte of that object is computed again; the "Track" buttons follow every object frame by
//! frame (the viewer goes with them). The model runs on its own thread with one memory per
//! object: this side renders the node's input at the frame, hands it over and stores the
//! matte that comes back (one file per object beside the scene). The frame's computation, the
//! frame read and the result stored are adam_engine::matte_track's, which the agent tools and
//! gear-comp run without a window: a shot gives the same files either way.

use crate::i18n::{fill, t};
use crate::knob;
use adam_engine::matte_track::{self as track, file_name, next_rev};
use adam_engine::{EdgeMaps, Engine, MatteObject, MatteParams, NodeKind, MATTE_OUTPUTS};
use adam_matte::track as mt;
use eframe::egui::{self, Color32, Pos2, Stroke};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

/// What the panel asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MatteCmd {
    /// Follow from the current frame: +1 forward, −1 backward, to the end of the shot.
    Track(i32),
    /// From the first key forward, then from it backward: the whole shot.
    TrackAll,
    Stop,
    /// Removes the selected object's clicks of the current frame.
    ClearFrame,
    /// Removes the selected object (its clicks and mattes).
    RemoveObject,
    /// Removes every object, click and matte.
    ClearAll,
    /// Shows a frame (the previous or next doubtful one).
    Goto(i32),
    /// The selected object's edges drawn again by an add-on.
    RefineEdges,
    /// Stops it.
    StopEdges,
    /// The selected object's clicked frames computed again (a setting of its computation changed).
    Recompute,
}

/// An object of a Matte node: the node's uid and the object's id.
type Oid = mt::Oid;

enum Op {
    Click(Vec<[f32; 3]>),
    Follow { reverse: bool },
    DropKey,
    /// The model's memory forgotten: of one object, or of all the node's (None).
    Forget(Option<u32>),
    /// The model loaded ahead (a Matte node was selected): the first click answers sooner.
    Warm,
    /// The model let go, with what it remembers (the card's memory given back; it loads again
    /// at the next job).
    Unload,
}

type Frame = mt::Frame;

struct Job {
    oid: Oid,
    model: String,
    frames: usize,
    frame: i32,
    op: Op,
    /// The input's pixels at the frame.
    img: Option<Frame>,
    /// The object against the sky (MatteObject::sky).
    sky: bool,
    /// The object or one of its parts (MatteObject::part).
    part: u32,
    /// The fingerprint of the object's clicks when the job was sent (track::clicks_fingerprint),
    /// kept with its matte: what it was computed from, whatever changed while it was.
    clicks: u64,
}

struct Done {
    oid: Oid,
    frame: i32,
    clicks: u64,
    result: Result<mt::Computed, String>,
    ms: f64,
}

struct Worker {
    tx: Sender<Job>,
    rx: Receiver<Done>,
}

/// The model, its text when it is not installed in the user's language.
fn segmenter() -> Box<dyn mt::Segmenter> {
    let missing: mt::MissingText = Box::new(|name, data| fill(t("Matte model “{}” not installed (folder models/matte/{} beside the program or in {})"), &[&name, &name, &data.display()]));
    Box::new(mt::ModelSegmenter::new(adam_core::platform::data_dir()).with_missing_text(missing))
}

/// One job of the model's thread: the frame's matte (adam_matte::track::compute, as without a
/// window).
fn work(seg: &mut dyn mt::Segmenter, j: Job) -> anyhow::Result<mt::Computed> {
    let Some(img) = j.img else { anyhow::bail!("no image") };
    let op = match j.op {
        Op::Click(points) => mt::Op::Click(points),
        Op::Follow { reverse } => mt::Op::Follow { reverse },
        Op::DropKey | Op::Forget(_) | Op::Warm | Op::Unload => unreachable!(),
    };
    mt::compute(seg, mt::Job { oid: j.oid, model: j.model, frames: j.frames, frame: j.frame, op, img, sky: j.sky, part: j.part })
}

/// The model's thread: one model loaded at a time, one memory per Matte object (`seg`: the
/// model, or a stand-in in the tests; `missing`: why it cannot run now, if it cannot).
fn spawn(mut seg: Box<dyn mt::Segmenter>, missing: fn() -> Option<&'static str>) -> Worker {
    let (tx, jobs) = channel::<Job>();
    let (done, rx) = channel::<Done>();
    std::thread::Builder::new()
        .name("matte".into())
        .spawn(move || {
            while let Ok(j) = jobs.recv() {
                match j.op {
                    Op::DropKey => {
                        seg.drop_key(j.oid, &j.model, j.frame);
                        continue;
                    }
                    Op::Forget(object) => {
                        seg.forget(j.oid.0, object);
                        continue;
                    }
                    Op::Unload => {
                        seg.unload();
                        continue;
                    }
                    Op::Warm => {
                        // an error shows at the first real job
                        if missing().is_none() {
                            seg.warm(&j.model);
                        }
                        continue;
                    }
                    _ => {}
                }
                let (oid, frame, clicks) = (j.oid, j.frame, j.clicks);
                let t0 = Instant::now();
                let result = match missing() {
                    Some(line) => Err(line.to_string()),
                    None => work(seg.as_mut(), j).map_err(|e| e.to_string()),
                };
                if done.send(Done { oid, frame, clicks, result, ms: t0.elapsed().as_secs_f64() * 1e3 }).is_err() {
                    break;
                }
            }
        })
        .expect("matte thread");
    Worker { tx, rx }
}

struct Pending {
    oid: Oid,
    frame: i32,
    op: Op,
}

/// An add-on drawing an object's edges: its mattes guide it, each result replaces the frame's
/// matte.
struct EdgesRun {
    oid: Oid,
    path: std::path::PathBuf,
    /// Timeline frame of a file frame: + the Read's offset; a still: the frame it was asked on.
    offset: i32,
    still: Option<i32>,
    job: crate::edge_task::Job,
    guide: Arc<crate::edge_task::Guide>,
    stored: usize,
}

/// A run of the "Track" buttons: segments (from, to, direction) done one after the other,
/// every object of the node at each frame.
pub struct Run {
    uid: u64,
    /// Only this object (matte_track's `object`); None: every object with clicks.
    object: Option<u32>,
    segs: VecDeque<(i32, i32, i32)>,
    next: Option<i32>,
    pub frames: usize,
    t0: Instant,
}

#[derive(Default)]
pub struct MatteUi {
    worker: Option<Worker>,
    /// `worker` computes with a stand-in for the model (tests): no add-on needed.
    stand_in: bool,
    /// Jobs handed to the model and not back yet (true: following a run). While the model
    /// follows one frame, the next one is already read (two at most).
    in_flight: VecDeque<bool>,
    queue: VecDeque<Pending>,
    /// Matte nodes met (their objects' mattes, from a scene opened, are already in their files).
    nodes: HashSet<u64>,
    /// Each object's clicks as last seen (their changes are computed again).
    known: HashMap<Oid, BTreeMap<i32, Vec<[f32; 3]>>>,
    /// Objects whose key frames the model already has in memory (per model).
    primed: HashSet<(Oid, String)>,
    pub run: Option<Run>,
    /// Last state shown in the panel (computing, error…).
    pub status: String,
    pub error: bool,
    /// Duration of the last frame computed (ms).
    pub last_ms: f64,
    /// Matte files to write once the work stops.
    unsaved: HashSet<std::path::PathBuf>,
    /// GEAR_COMP_TEST_MATTE (tests): done.
    test_started: bool,
    /// Model asked to load ahead.
    warmed: String,
    /// Frames whose colour maps were made here (object, frame, revision): mattes from before
    /// the edge refinement, done once each.
    coloured: HashSet<(Oid, i32, u64)>,
    /// The brush paints where the colours decide (instead of adding or removing).
    pub refine_brush: bool,
    /// The object whose clicks and settings the panel shows.
    selected: Option<Oid>,
    /// A click being dragged in the viewer: its frame, object, index and where it is (image
    /// pixels, y down); the matte is computed again when it is let go.
    moving: Option<(i32, u32, usize, [f32; 2])>,
    /// The last frame read for the model (input's hash, frame): every object of a frame uses it.
    last_read: Option<((u64, i32), Frame)>,
    /// An add-on drawing an object's edges.
    edges: Option<EdgesRun>,
}

/// Before the scene is written to `scene`: each Matte object's file goes beside it (`mattes/`),
/// copied there when it was elsewhere (an untitled scene's, or a scene saved in another
/// folder), so the scene and its mattes travel together (farm, other workstations).
pub fn place_files(e: &mut Engine, scene: &std::path::Path) -> Vec<String> {
    let mut errors = Vec::new();
    let Some(dir) = scene.parent() else { return errors };
    let files: Vec<(usize, String, u64, u32, String)> = e
        .graph
        .ids()
        .filter_map(|i| {
            let n = e.graph.get(i)?;
            match &n.kind {
                NodeKind::Matte(mp) => Some(mp.objects.iter().filter(|o| !o.file.is_empty()).map(|o| (i, n.name.clone(), n.uid, o.id, o.file.clone())).collect::<Vec<_>>()),
                _ => None,
            }
        })
        .flatten()
        .collect();
    for (id, name, uid, object, file) in files {
        let old = e.matte_path(&file);
        if let Err(err) = e.mattes.save(&old) {
            errors.push(format!("{}: {err}", old.display()));
            continue;
        }
        let rel = file_name(&name, uid, object);
        let new = dir.join(&rel);
        if old != new && old.exists() {
            let copied = std::fs::create_dir_all(new.parent().unwrap_or(dir)).and_then(|_| std::fs::copy(&old, &new));
            if let Err(err) = copied {
                errors.push(format!("{}: {err}", new.display()));
                continue;
            }
            e.mattes.reload(&new);
        }
        if file != rel {
            if let Some(mp) = params_mut(e, id) {
                if let Some(o) = mp.object_mut(object) {
                    o.file = rel;
                }
                mp.rev = next_rev();
            }
        }
    }
    errors
}

/// The node with stable identifier `uid`.
impl MatteUi {
    /// The "Track" run under way, for its bar under the node in the graph: node, progress 0..1
    /// (frames done against those left in its segments), frames done.
    pub fn progress(&self, e: &Engine) -> Option<(usize, f32, usize)> {
        let r = self.run.as_ref()?;
        let id = node_of(e, r.uid)?;
        let left: usize = r.segs.iter().map(|(a, b, _)| (*b as i64 - *a as i64).unsigned_abs() as usize + 1).sum();
        let frac = r.frames as f32 / (r.frames + left).max(1) as f32;
        Some((id, frac.clamp(0.0, 1.0), r.frames))
    }
}

fn node_of(e: &Engine, uid: u64) -> Option<usize> {
    e.graph.ids().find(|&i| e.graph.get(i).is_some_and(|n| n.uid == uid && matches!(n.kind, NodeKind::Matte(_))))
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

/// Frames the model doubts (panel, timeline); the others it followed are FOLLOWED_COLOR.
pub const DOUBT_COLOR: Color32 = Color32::from_rgb(235, 70, 60);
pub const FOLLOWED_COLOR: Color32 = Color32::from_rgb(110, 140, 190);

/// Colours of the objects' clicks in the viewer, one after the other.
const OBJECT_COLORS: [Color32; 6] = [
    Color32::from_rgb(70, 200, 90),
    Color32::from_rgb(140, 190, 230),
    Color32::from_rgb(240, 190, 60),
    Color32::from_rgb(200, 120, 230),
    Color32::from_rgb(90, 220, 210),
    Color32::from_rgb(240, 140, 100),
];

impl MatteUi {
    /// A Matte node is selected: its model starts loading (several seconds the first time).
    pub fn warm(&mut self, model: &str) {
        if self.warmed == model || self.missing().is_some() {
            return;
        }
        // not on this computer yet: the panel offers its download, and it loads once it is there
        if crate::model_files::set(crate::model_files::Kind::Matte, model).is_some_and(crate::model_files::offered) {
            return;
        }
        self.warmed = model.to_string();
        let w = self.worker.get_or_insert_with(|| spawn(segmenter(), crate::addons_ai::masks_missing));
        let _ = w.tx.send(Job { oid: (0, 0), model: model.to_string(), frames: 1, frame: 0, op: Op::Warm, img: None, sky: false, part: 0, clicks: 0 });
    }

    /// Lets the model go (another one needs the card's memory): it loads again, and computes
    /// what it remembered again, at the next job.
    pub fn unload(&mut self) {
        self.primed.clear();
        self.warmed.clear();
        if let Some(w) = &self.worker {
            let _ = w.tx.send(Job { oid: (0, 0), model: String::new(), frames: 1, frame: 0, op: Op::Unload, img: None, sky: false, part: 0, clicks: 0 });
        }
    }

    pub fn busy(&self) -> bool {
        !self.in_flight.is_empty() || !self.queue.is_empty() || self.run.is_some()
    }

    /// A panel whose frames are computed by `seg` instead of the model (tests).
    #[cfg(test)]
    fn with_segmenter(seg: Box<dyn mt::Segmenter>) -> MatteUi {
        MatteUi { worker: Some(spawn(seg, || None)), stand_in: true, ..Default::default() }
    }

    /// The line to show when no add-on can run the model.
    fn missing(&self) -> Option<&'static str> {
        if self.stand_in {
            None
        } else {
            crate::addons_ai::masks_missing()
        }
    }

    /// `matte_track` in the window: the run started as by the Track buttons (from `from`, the
    /// current frame by default, over the timeline's `range` unless `first` / `last` say
    /// otherwise), computed while the interface stays free and followed with matte_status.
    pub fn tool_track(&mut self, e: &mut Engine, a: &serde_json::Value, range: Option<(i32, i32)>) -> Result<serde_json::Value, String> {
        let id = a.get("id").and_then(serde_json::Value::as_u64).ok_or("missing argument “id”")? as usize;
        let req = track::TrackRequest::from_args(a)?;
        let p = track::plan(e, id, &req, range)?;
        if let Some(line) = self.missing() {
            return Err(line.to_string());
        }
        if adam_matte::find_model(&p.model, &adam_core::platform::data_dir()).is_none() {
            return Err(format!("the Matte model “{}” is not on this computer: the Matte panel offers its download (the user's choice)", p.model));
        }
        if self.run.is_some() {
            return Err("a Matte run already goes on: follow it with matte_status (the panel's Stop ends it)".into());
        }
        // the clicked frames: computed again (as a changed setting does), every object chosen
        if req.direction == track::Direction::Keys {
            for &o in &p.objects {
                self.forget_memory((p.uid, o));
            }
            return Ok(serde_json::json!({"ok": true, "objects": p.objects, "note": "the clicked frames are being computed: follow them with matte_status"}));
        }
        if p.is_empty() {
            return Ok(serde_json::json!({"ok": true, "objects": p.objects, "frames": 0, "note": "nothing to follow that way from this frame"}));
        }
        let frames = p.len();
        self.run = Some(Run { uid: p.uid, object: req.object, segs: p.segs, next: None, frames: 0, t0: Instant::now() });
        self.status.clear();
        self.error = false;
        Ok(serde_json::json!({"ok": true, "objects": p.objects, "frames": frames, "range": p.range.map(|(a, b)| [a, b]), "note": "started: the window follows the objects frame by frame (the viewer shows them); follow it with matte_status"}))
    }

    /// `matte_status` in the window: the run under way and the panel's last message.
    pub fn status_json(&self, e: &Engine) -> serde_json::Value {
        let run = self.progress(e).map(|(id, frac, frames)| serde_json::json!({"node": id, "frames_done": frames, "progress": (frac * 1000.0).round() / 1000.0}));
        serde_json::json!({"running": self.busy(), "run": run, "status": self.status, "error": self.error, "last_frame_ms": self.last_ms.round()})
    }

    /// The object the panel shows for the node `uid`: the one picked, else the last one.
    pub fn selected_object(&self, uid: u64, mp: &MatteParams) -> Option<u32> {
        self.selected.filter(|s| s.0 == uid && mp.object(s.1).is_some()).map(|s| s.1).or(mp.objects.last().map(|o| o.id))
    }

    /// Forgets the mattes and the model's memory of object `object` of node `id` (all with None).
    fn drop_mattes(&mut self, e: &mut Engine, id: usize, object: Option<u32>) {
        let Some(uid) = e.graph.get(id).map(|n| n.uid) else { return };
        self.queue.retain(|p| p.oid.0 != uid || object.is_some_and(|o| p.oid.1 != o));
        let files: Vec<String> = params(e, id).map(|mp| mp.objects.iter().filter(|o| object.is_none_or(|x| o.id == x)).map(|o| o.file.clone()).collect()).unwrap_or_default();
        for file in files.into_iter().filter(|f| !f.is_empty()) {
            let path = e.matte_path(&file);
            e.mattes.clear(&path, ..);
            self.unsaved.insert(path);
        }
        self.known.retain(|k, _| k.0 != uid || object.is_some_and(|o| k.1 != o));
        self.primed.retain(|(k, _)| k.0 != uid || object.is_some_and(|o| k.1 != o));
        if let Some(w) = &self.worker {
            let _ = w.tx.send(Job { oid: (uid, object.unwrap_or(0)), model: String::new(), frames: 1, frame: 0, op: Op::Forget(object), img: None, sky: false, part: 0, clicks: 0 });
        }
    }

    /// The model forgets object `oid` (its key frames, its memory) and the panel forgets what it
    /// gave it: watch_keys then sends every clicked frame of it again. A click removed since the
    /// model last saw the object (by an agent's matte_clear, between two looks) cannot stay a
    /// key frame of its memory.
    fn forget_memory(&mut self, oid: Oid) {
        self.known.remove(&oid);
        self.primed.retain(|(k, _)| *k != oid);
        if let Some(w) = &self.worker {
            let _ = w.tx.send(Job { oid, model: String::new(), frames: 1, frame: 0, op: Op::Forget(Some(oid.1)), img: None, sky: false, part: 0, clicks: 0 });
        }
    }

    /// Panel buttons.
    pub fn command(&mut self, e: &mut Engine, id: usize, c: MatteCmd, range: Option<(i32, i32)>) {
        let Some(uid) = e.graph.get(id).map(|n| n.uid) else { return };
        let frame = e.graph.frame;
        let selected = params(e, id).and_then(|mp| self.selected_object(uid, mp));
        // what only the model can do, without it: said, nothing started
        if matches!(c, MatteCmd::Track(_) | MatteCmd::TrackAll | MatteCmd::Recompute) {
            if let Some(line) = self.missing() {
                self.status = line.to_string();
                self.error = true;
                return;
            }
        }
        match c {
            // the window shows the frame
            MatteCmd::Goto(_) | MatteCmd::RefineEdges => {}
            // forgotten as seen: watch_keys sends every clicked frame of it again
            MatteCmd::Recompute => {
                if let Some(s) = selected {
                    self.forget_memory((uid, s));
                }
            }
            MatteCmd::StopEdges => {
                if let Some(r) = &self.edges {
                    r.job.cancel();
                }
            }
            MatteCmd::Stop => {
                self.run = None;
                self.queue.retain(|p| !matches!(p.op, Op::Follow { .. }));
                self.status = t("Stopped.").to_string();
                self.error = false;
            }
            MatteCmd::ClearFrame => {
                if let Some(o) = selected.and_then(|s| params_mut(e, id)?.object_mut(s)) {
                    o.keys.remove(&frame);
                }
            }
            MatteCmd::RemoveObject => {
                let Some(s) = selected else { return };
                self.run = None;
                self.drop_mattes(e, id, Some(s));
                if let Some(mp) = params_mut(e, id) {
                    mp.objects.retain(|o| o.id != s);
                    mp.rev = next_rev();
                }
                e.graph.rehash(&e.sources);
            }
            MatteCmd::ClearAll => {
                self.run = None;
                self.drop_mattes(e, id, None);
                if let Some(mp) = params_mut(e, id) {
                    mp.objects.clear();
                    mp.rev = next_rev();
                }
                e.graph.rehash(&e.sources);
            }
            MatteCmd::Track(_) | MatteCmd::TrackAll => {
                let Some((first, last)) = range else {
                    self.status = t("Tracking needs a sequence or a video").to_string();
                    self.error = true;
                    return;
                };
                let Some(mp) = params(e, id) else { return };
                let Some(&k0) = mp.key_frames().iter().next() else {
                    self.status = t("Click on the object in the viewer first.").to_string();
                    self.error = true;
                    return;
                };
                let dir = match c {
                    MatteCmd::Track(1) => track::Direction::Forward,
                    MatteCmd::Track(_) => track::Direction::Backward,
                    _ => track::Direction::All,
                };
                let segs = track::segments(dir, frame, k0, first, last);
                if segs.is_empty() {
                    return;
                }
                self.run = Some(Run { uid, object: None, segs, next: None, frames: 0, t0: Instant::now() });
                self.status.clear();
                self.error = false;
            }
        }
    }

    /// Each update: results stored, clicks that changed sent, the next frame of a run.
    /// Returns true while something is being computed (the caller repaints).
    pub fn pump(&mut self, e: &mut Engine, ctx: &egui::Context, range: Option<(i32, i32)>) -> bool {
        // Esc stops a run (consumed: it closes no window), unless it only leaves a text field
        if self.run.is_some() && crate::guide_ui::take_esc(ctx) {
            self.run = None;
            self.queue.retain(|p| !matches!(p.op, Op::Follow { .. }));
            self.status = t("Stopped.").to_string();
        }
        // GEAR_COMP_TEST_MATTE=clicks: the clicks saved in the scene computed at opening; =all: then
        // the whole shot followed (tests, screenshots)
        if !self.test_started && range.is_some() {
            if let Ok(v) = std::env::var("GEAR_COMP_TEST_MATTE") {
                let ids: Vec<usize> = e.graph.ids().filter(|&i| params(e, i).is_some()).collect();
                if !ids.is_empty() {
                    self.test_started = true;
                    for &i in &ids {
                        if let Some(n) = e.graph.get(i) {
                            self.nodes.insert(n.uid);
                            for o in params(e, i).map(|mp| mp.objects.as_slice()).unwrap_or(&[]) {
                                self.known.insert((n.uid, o.id), BTreeMap::new());
                            }
                        }
                    }
                    if v == "all" {
                        self.command(e, ids[0], MatteCmd::TrackAll, range);
                    }
                }
            }
        }
        self.receive(e);
        self.follow_edges(e, ctx);
        self.watch_keys(e);
        let following = self.in_flight.iter().all(|f| *f);
        if self.queue.is_empty() && self.in_flight.len() < 2 && following {
            self.advance_run(e, range);
        }
        let next_follows = matches!(self.queue.front().map(|p| &p.op), Some(Op::Follow { .. }));
        if self.in_flight.is_empty() || (self.in_flight.len() < 2 && following && next_follows) {
            self.send_next(e, range);
        }
        if !self.busy() {
            self.colour_old(e);
        }
        let busy = self.busy();
        // written when the work stops, and every 25 frames of a long run (a crash loses little)
        let long_run = self.run.as_ref().is_some_and(|r| r.frames > 0 && r.frames % 25 == 0 && !self.in_flight.is_empty());
        if (!busy || long_run) && !self.unsaved.is_empty() {
            for p in std::mem::take(&mut self.unsaved) {
                if let Err(err) = e.mattes.save(&p) {
                    self.status = fill(t("Matte file not written ({}): {}"), &[&p.display(), &err]);
                    self.error = true;
                }
            }
        }
        busy
    }

    /// "Refine edges": the selected object's mattes (within the in / out marks if set)
    /// given with the frames of the Read upstream to the add-on that draws edges.
    pub fn refine_edges(&mut self, e: &mut Engine, id: usize) {
        if !crate::edge_task::available() {
            (self.status, self.error) = (crate::edge_task::no_addon(), true);
            return;
        }
        self.start_edges(e, id);
    }

    fn start_edges(&mut self, e: &mut Engine, id: usize) {
        let fail = |st: &mut Self, msg: &str| {
            st.status = msg.to_string();
            st.error = true;
        };
        if self.edges.is_some() {
            return fail(self, t("An object's edges are already being drawn."));
        }
        let Some(node) = e.graph.get(id).cloned() else { return };
        let Some(ob) = params(e, id).and_then(|mp| mp.object(self.selected_object(node.uid, mp)?)).filter(|o| !o.file.is_empty()).cloned() else {
            return fail(self, t("Click on the object in the viewer first."));
        };
        // the Read the image comes from (the first inputs up)
        let mut at = node.inputs.first().copied().flatten();
        let (path, offset) = loop {
            let Some(n) = at.and_then(|i| e.graph.get(i)) else {
                return fail(self, t("Refining the edges needs a Read above the Matte node."));
            };
            if let NodeKind::Read { path, frame_offset, .. } = &n.kind {
                break (path.clone(), *frame_offset);
            }
            at = n.inputs.first().copied().flatten();
        };
        let file = e.matte_path(&ob.file);
        let still = !adam_engine::is_timeline_read(&path);
        let frame = e.graph.frame;
        let frames: Vec<i32> = if still {
            vec![frame]
        } else {
            let (a, b) = e.graph.in_out.unwrap_or((i32::MIN, i32::MAX));
            e.mattes.frames(&file).into_iter().filter(|f| (a..=b).contains(f)).collect()
        };
        let mut mattes = BTreeMap::new();
        for &f in &frames {
            if let Some((w, h, m)) = e.mattes.alpha(&file, f) {
                mattes.insert(if still { 0 } else { f - offset }, (w as usize, h as usize, m.iter().map(|v| *v > 0.5).collect()));
            }
        }
        let (Some(&first), Some(&last)) = (mattes.keys().next(), mattes.keys().next_back()) else {
            return fail(self, t("Follow the object first: the edges are drawn from its mattes."));
        };
        let n = mattes.len();
        let guide = Arc::new(crate::edge_task::Guide::new(mattes, 4096));
        let spec = crate::edge_task::Spec { path, first, last, still, guide: guide.clone() };
        let job = crate::edge_task::Job::start(spec);
        self.edges = Some(EdgesRun { oid: (node.uid, ob.id), path: file, offset, still: still.then_some(frame), job, guide, stored: 0 });
        self.status = fill(t("Refining the edges of {} frame(s): you can keep working."), &[&n]);
        self.error = false;
    }

    /// The add-on's results stored, the end shown.
    fn follow_edges(&mut self, e: &mut Engine, ctx: &egui::Context) {
        let Some(r) = self.edges.as_mut() else { return };
        ctx.request_repaint_after(std::time::Duration::from_millis(500));
        let results = std::mem::take(&mut *r.guide.out.lock().unwrap());
        let id = node_of(e, r.oid.0);
        if !results.is_empty() {
            for (f, w, h, m) in results {
                let f = r.still.unwrap_or(f + r.offset);
                e.mattes.set(&r.path, f, w as u32, h as u32, &m, None);
                if let Some(o) = id.and_then(|i| params_mut(e, i)?.object_mut(r.oid.1)) {
                    o.ai_edges.insert(f);
                }
                r.stored += 1;
            }
            self.unsaved.insert(r.path.clone());
            if let Some(mp) = id.and_then(|i| params_mut(e, i)) {
                mp.rev = next_rev();
            }
            e.graph.rehash(&e.sources);
        }
        match r.job.snapshot().done {
            None => {}
            Some(Ok(_)) => {
                let empty = r.guide.empty.lock().unwrap().len();
                self.status = fill(t("Edges drawn again on {} frame(s)"), &[&r.stored]);
                if empty > 0 {
                    self.status += &fill(t(" — {} frame(s) kept as they were: the model did not see the object there"), &[&empty]);
                }
                self.error = false;
                self.edges = None;
            }
            Some(Err(err)) => {
                self.status = crate::i18n::t_dyn(&err).to_string();
                self.error = true;
                self.edges = None;
            }
        }
    }

    /// The progress on an object's edges (panel).
    fn edges_progress(&self) -> Option<crate::edge_task::Status> {
        self.edges.as_ref().map(|r| r.job.snapshot())
    }

    /// A matte of the current frame without what its edge refinement needs (computed before
    /// it, or by an earlier version): made from the node's input, one object per update.
    fn colour_old(&mut self, e: &mut Engine) {
        let frame = e.graph.frame;
        let todo = e.graph.ids().find_map(|i| {
            let n = e.graph.get(i)?;
            let NodeKind::Matte(mp) = &n.kind else { return None };
            let input = n.inputs.first().copied().flatten()?;
            let o = mp.objects.iter().find(|o| !o.file.is_empty() && o.edges > 0.0 && !o.sky && !o.ai_edges.contains(&frame) && !self.coloured.contains(&((n.uid, o.id), frame, mp.rev)))?;
            Some((i, (n.uid, o.id), mp.rev, o.file.clone(), input))
        });
        let Some((id, oid, rev, file, input)) = todo else { return };
        self.coloured.insert((oid, frame, rev));
        let path = e.matte_path(&file);
        if e.mattes.has_edges(&path, frame) {
            return;
        }
        let Some((mw, mh, alpha)) = e.mattes.alpha(&path, frame) else { return };
        let (w, h) = e.graph.size(input, &e.sources);
        let level = adam_engine::matte::read_level_for(w, h, adam_matte::image::MATTE_LONG as u32);
        let (rw, rh, px) = e.read_level(input, level);
        if rw == 0 || rh == 0 {
            return;
        }
        let lin: Vec<f32> = px.iter().flat_map(|c| [c[0], c[1], c[2]]).collect();
        let lin = if (rw, rh) == (mw, mh) { lin } else { adam_matte::image::resize(&lin, 3, rw as usize, rh as usize, mw as usize, mh as usize) };
        let (cw, ch, colours, mixed) = mt::edge_maps(&lin, &alpha, mw as usize, mh as usize);
        e.mattes.set(&path, frame, mw, mh, &alpha, Some(&EdgeMaps { cw: cw as u32, ch: ch as u32, colours: &colours, mixed: &mixed }));
        self.unsaved.insert(path);
        let rev = next_rev();
        if let Some(mp) = params_mut(e, id) {
            mp.rev = rev;
        }
        self.coloured.insert((oid, frame, rev));
        e.graph.rehash(&e.sources);
    }

    fn receive(&mut self, e: &mut Engine) {
        let Some(w) = &self.worker else { return };
        let mut changed = false;
        while let Ok(d) = w.rx.try_recv() {
            if std::env::var_os("GEAR_COMP_MATTE_DEBUG").is_some() {
                note!("matte: frame {} of {:?} back in {:.0} ms: {:?}", d.frame, d.oid, d.ms, d.result.as_ref().map(|r| (r.w, r.h, r.present)));
            }
            self.in_flight.pop_front();
            self.last_ms = d.ms;
            let Some(id) = node_of(e, d.oid.0) else { continue };
            if params(e, id).and_then(|mp| mp.object(d.oid.1)).is_none() {
                continue;
            }
            match d.result {
                Ok(c) => {
                    let present = c.present;
                    if let Some(path) = track::store(e, id, d.oid.1, d.frame, &c, d.clicks) {
                        self.unsaved.insert(path);
                    }
                    // a frame of a run counts once, with the node's first object
                    let only = self.run.as_ref().and_then(|r| r.object);
                    let first = params(e, id).and_then(|mp| mp.objects.iter().find(|o| !o.keys.is_empty() && only.is_none_or(|x| o.id == x))).map(|o| o.id);
                    if let Some(r) = self.run.as_mut().filter(|r| r.uid == d.oid.0 && first == Some(d.oid.1)) {
                        r.frames += 1;
                    }
                    self.status = if present { fill(t("Frame {} computed ({} ms)"), &[&d.frame, &(d.ms as i64)]) } else { fill(t("Frame {}: the object is not visible"), &[&d.frame]) };
                    self.error = false;
                    changed = true;
                }
                Err(err) => {
                    self.status = err;
                    self.error = true;
                    self.run = None;
                    self.queue.clear();
                }
            }
        }
        if changed {
            e.graph.rehash(&e.sources);
        }
    }

    /// Clicks added or removed (viewer, undo, panel): those frames are computed again.
    fn watch_keys(&mut self, e: &mut Engine) {
        let nodes: Vec<(u64, String, Vec<(u32, BTreeMap<i32, Vec<[f32; 3]>>)>)> = e
            .graph
            .ids()
            .filter_map(|i| {
                let n = e.graph.get(i)?;
                match &n.kind {
                    NodeKind::Matte(mp) => Some((n.uid, mp.model.clone(), mp.objects.iter().map(|o| (o.id, o.keys.clone())).collect())),
                    _ => None,
                }
            })
            .collect();
        for (uid, model, objects) in nodes {
            // a node met for the first time (scene opened): its mattes are in its files
            if self.nodes.insert(uid) {
                for (o, keys) in objects {
                    self.known.insert((uid, o), keys);
                }
                continue;
            }
            // objects gone (removed, undone): the model forgets them
            let gone: Vec<Oid> = self.known.keys().filter(|k| k.0 == uid && !objects.iter().any(|(o, _)| *o == k.1)).copied().collect();
            for oid in gone {
                self.known.remove(&oid);
                self.primed.retain(|(k, _)| *k != oid);
                self.queue.retain(|p| p.oid != oid);
                if let Some(w) = &self.worker {
                    let _ = w.tx.send(Job { oid, model: String::new(), frames: 1, frame: 0, op: Op::Forget(Some(oid.1)), img: None, sky: false, part: 0, clicks: 0 });
                }
            }
            for (object, keys) in objects {
                let oid = (uid, object);
                let empty = BTreeMap::new();
                let old = self.known.get(&oid).unwrap_or(&empty);
                if *old == keys {
                    continue;
                }
                let frames: Vec<i32> = old.keys().chain(keys.keys()).copied().collect::<std::collections::BTreeSet<_>>().into_iter().collect();
                let old = old.clone();
                for f in frames {
                    match (old.get(&f), keys.get(&f)) {
                        (a, Some(b)) if a != Some(b) => {
                            self.queue.retain(|p| !(p.oid == oid && p.frame == f));
                            self.queue.push_back(Pending { oid, frame: f, op: Op::Click(b.clone()) });
                        }
                        (Some(_), None) => {
                            self.queue.retain(|p| !(p.oid == oid && p.frame == f));
                            if let Some(w) = &self.worker {
                                let _ = w.tx.send(Job { oid, model: model.clone(), frames: 1, frame: f, op: Op::DropKey, img: None, sky: false, part: 0, clicks: 0 });
                            }
                            // the frame keeps no matte of its own any more
                            if let Some(id) = node_of(e, uid) {
                                let file = params(e, id).and_then(|mp| mp.object(object)).map(|o| o.file.clone()).unwrap_or_default();
                                if !file.is_empty() {
                                    let path = e.matte_path(&file);
                                    e.mattes.clear(&path, f..=f);
                                    self.unsaved.insert(path);
                                    if let Some(mp) = params_mut(e, id) {
                                        mp.rev = next_rev();
                                        if let Some(o) = mp.object_mut(object) {
                                            o.ai_edges.remove(&f);
                                        }
                                    }
                                    e.graph.rehash(&e.sources);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                self.known.insert(oid, keys);
            }
        }
    }

    /// The next frame of the run in progress, queued for every object with clicks.
    fn advance_run(&mut self, e: &mut Engine, _range: Option<(i32, i32)>) {
        let Some(r) = self.run.as_mut() else { return };
        let only = r.object;
        let Some(objects) = node_of(e, r.uid).and_then(|id| params(e, id)).map(|mp| mp.objects.iter().filter(|o| !o.keys.is_empty() && only.is_none_or(|x| o.id == x)).map(|o| o.id).collect::<Vec<u32>>()) else {
            self.run = None;
            return;
        };
        loop {
            let Some(&(a, b, d)) = r.segs.front() else {
                let s = r.t0.elapsed().as_secs_f64();
                self.status = fill(t("Followed {} frame(s) in {} s"), &[&r.frames, &format!("{s:.1}")]);
                self.run = None;
                return;
            };
            let f = match r.next {
                None => a,
                Some(p) => p + d,
            };
            if (d > 0 && f > b) || (d < 0 && f < b) {
                r.segs.pop_front();
                r.next = None;
                continue;
            }
            r.next = Some(f);
            for &o in &objects {
                self.queue.push_back(Pending { oid: (r.uid, o), frame: f, op: Op::Follow { reverse: d < 0 } });
            }
            return;
        }
    }

    /// The first queued job handed to the model with its frame's image.
    fn send_next(&mut self, e: &mut Engine, range: Option<(i32, i32)>) {
        let Some(p) = self.queue.pop_front() else { return };
        let Some(id) = node_of(e, p.oid.0) else { return };
        let Some(mp) = params(e, id).cloned() else { return };
        let Some(ob) = mp.object(p.oid.1) else { return };
        // an object new to the model: its other key frames first (they are its memory)
        if !self.primed.contains(&(p.oid, mp.model.clone())) {
            self.primed.insert((p.oid, mp.model.clone()));
            let mut first = Vec::new();
            for (f, pts) in &ob.keys {
                if matches!(p.op, Op::Click(_)) && *f == p.frame {
                    continue;
                }
                first.push(Pending { oid: p.oid, frame: *f, op: Op::Click(pts.clone()) });
            }
            if !first.is_empty() {
                self.queue.push_front(p);
                for q in first.into_iter().rev() {
                    self.queue.push_front(q);
                }
                return self.send_next(e, range);
            }
        }
        let Some(input) = e.graph.get(id).and_then(|n| n.inputs.first().copied().flatten()) else {
            self.status = t("Connect an image to the Matte node.").to_string();
            self.error = true;
            self.run = None;
            self.queue.clear();
            return;
        };
        if e.graph.frame != p.frame {
            e.set_frame(p.frame);
        }
        // read once for all the objects of the frame
        let key = (e.graph.get(input).map_or(0, |n| n.hash), p.frame);
        let img = match self.last_read.as_ref().filter(|(k, _)| *k == key) {
            Some((_, img)) => img.clone(),
            None => {
                let img = track::read_frame(e, input, p.frame);
                self.last_read = Some((key, img.clone()));
                img
            }
        };
        let (rw, rh) = (img.0, img.1);
        if rw == 0 || rh == 0 {
            return;
        }
        let full = e.graph.size(input, &e.sources);
        let op = match p.op {
            // clicks: full-resolution pixels y up in the settings, y down at the read size here
            Op::Click(pts) => Op::Click(track::clicks_at(&pts, full, (rw, rh))),
            o => o,
        };
        let frames = range.map(|(a, b)| (b - a + 1).max(1) as usize).unwrap_or(1);
        let worker = self.worker.get_or_insert_with(|| spawn(segmenter(), crate::addons_ai::masks_missing));
        let follow = matches!(op, Op::Follow { .. });
        let clicks = track::clicks_fingerprint(&mp.model, ob);
        if worker.tx.send(Job { oid: p.oid, model: mp.model.clone(), frames, frame: p.frame, op, img: Some(img), sky: ob.sky, part: ob.part, clicks }).is_ok() {
            self.in_flight.push_back(follow);
            if self.status.is_empty() || !self.error {
                self.status = fill(t("Computing frame {}…"), &[&p.frame]);
            }
        }
    }

    /// Clicks of the current frame in the viewer: a click starts a new object, Alt + click
    /// adds to the selected one, Shift + click marks what is not it, a click on a point selects
    /// its object, dragging a point moves it, Ctrl + click on a point removes it.
    #[allow(clippy::too_many_arguments)]
    pub fn viewer(&mut self, ctx: &egui::Context, resp: &egui::Response, painter: &egui::Painter, uid: u64, mp: &mut MatteParams, frame: i32, size: (u32, u32), to_img: &dyn Fn(Pos2) -> [f32; 2], to_scr: &dyn Fn([f32; 2]) -> Pos2) {
        let hf = size.1 as f32;
        let pointer = ctx.input(|i| i.pointer.interact_pos());
        let (shift, ctrl, alt) = ctx.input(|i| (i.modifiers.shift, i.modifiers.command, i.modifiers.alt));
        let inside = |p: [f32; 2]| [p[0].clamp(0.0, size.0 as f32), p[1].clamp(0.0, hf)];
        let selected = self.selected_object(uid, mp);
        // without the model the clicks only show: a changed click could not be computed
        let locked = self.missing().is_some();
        if locked {
            self.moving = None;
        }
        // a point dragged: follows the mouse, set where it is let go
        if let Some((f, o, k, _)) = self.moving {
            if f != frame || mp.object(o).and_then(|ob| ob.keys.get(&frame)).is_none_or(|p| k >= p.len()) {
                self.moving = None;
            } else if resp.drag_stopped() || !ctx.input(|i| i.pointer.primary_down()) {
                let (_, _, _, at) = self.moving.take().expect("a point moving");
                if let Some(q) = mp.object_mut(o).and_then(|ob| ob.keys.get_mut(&frame)).and_then(|p| p.get_mut(k)) {
                    (q[0], q[1]) = (at[0], hf - at[1]);
                }
            } else if let Some(m) = pointer {
                self.moving = Some((f, o, k, inside(to_img(m))));
            }
        }
        let origin = ctx.input(|i| i.pointer.press_origin());
        let mut hover = None;
        for (n, ob) in mp.objects.iter().enumerate() {
            let Some(pts) = ob.keys.get(&frame) else { continue };
            let col = OBJECT_COLORS[n % OBJECT_COLORS.len()];
            for (k, q) in pts.iter().enumerate() {
                let moved = self.moving.filter(|m| m.1 == ob.id && m.2 == k).map(|m| m.3);
                let c = to_scr(moved.unwrap_or([q[0], hf - q[1]]));
                if pointer.is_some_and(|m| m.distance(c) < 9.0) {
                    hover = Some((ob.id, k));
                }
                if !locked && resp.drag_started_by(egui::PointerButton::Primary) && !ctrl && self.moving.is_none() && origin.is_some_and(|o| o.distance(c) < 9.0) {
                    self.moving = Some((frame, ob.id, k, [q[0], hf - q[1]]));
                    self.selected = Some((uid, ob.id));
                }
                let (fill_col, sign) = if q[2] > 0.5 { (col, "+") } else { (Color32::from_rgb(230, 70, 60), "−") };
                let r = if hover == Some((ob.id, k)) { 8.0 } else { 6.5 };
                // the selected object's points ringed in white
                if selected == Some(ob.id) && mp.objects.len() > 1 {
                    painter.circle_stroke(c, r + 3.0, Stroke::new(2.0, Color32::WHITE));
                }
                painter.circle_filled(c, r, fill_col);
                painter.circle_stroke(c, r, Stroke::new(1.5, Color32::BLACK));
                painter.text(c, egui::Align2::CENTER_CENTER, sign, egui::FontId::proportional(13.0), Color32::BLACK);
            }
        }
        // other key frames: a hint where the clicks are
        let keys = mp.key_frames();
        if mp.objects.iter().all(|o| o.keys.get(&frame).is_none_or(|p| p.is_empty())) && !keys.is_empty() {
            let keys: Vec<String> = keys.iter().take(8).map(|k| k.to_string()).collect();
            painter.text(resp.rect.left_bottom() + egui::vec2(10.0, -30.0), egui::Align2::LEFT_BOTTOM, fill(t("Matte: clicks on frames {}"), &[&keys.join(", ")]), egui::FontId::proportional(12.0), Color32::from_gray(200));
        }
        painter.text(
            resp.rect.left_bottom() + egui::vec2(10.0, -12.0),
            egui::Align2::LEFT_BOTTOM,
            if locked {
                t("Matte: the masks add-on is not installed (the clicks only show)")
            } else {
                t("Matte: click a new object · Alt+click: add to the selected one · Shift+click: not it · drag a point: move it · Ctrl+click a point: remove it")
            },
            egui::FontId::proportional(12.0),
            Color32::from_rgb(255, 210, 60),
        );
        if locked {
            // a click on a point still selects its object (its settings in the panel)
            if hover.is_some() {
                ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
            }
            if let Some((o, _)) = hover.filter(|_| resp.clicked()) {
                self.selected = Some((uid, o));
            }
            return;
        }
        if ctrl && hover.is_some() {
            ctx.set_cursor_icon(egui::CursorIcon::NotAllowed);
        } else if self.moving.is_some() {
            ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
        } else if hover.is_some() {
            ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
        } else if resp.hovered() {
            ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
        }
        if !resp.clicked() {
            return;
        }
        let Some(m) = pointer else { return };
        if let Some((o, k)) = hover {
            if ctrl {
                if let Some(ob) = mp.object_mut(o) {
                    if let Some(pts) = ob.keys.get_mut(&frame) {
                        pts.remove(k);
                        if pts.is_empty() {
                            ob.keys.remove(&frame);
                        }
                    }
                }
                // an object without a click left is gone
                mp.objects.retain(|ob| ob.id != o || !ob.keys.is_empty());
            } else {
                self.selected = Some((uid, o));
            }
            return;
        }
        if ctrl {
            return;
        }
        let p = to_img(m);
        if p[0] < 0.0 || p[1] < 0.0 || p[0] > size.0 as f32 || p[1] > hf {
            return;
        }
        let q = [p[0], hf - p[1], if shift { 0.0 } else { 1.0 }];
        // Shift (not it) and Alt (more of it): the selected object; otherwise a new one
        match selected.filter(|_| shift || alt) {
            Some(o) => {
                if let Some(ob) = mp.object_mut(o) {
                    ob.keys.entry(frame).or_default().push(q);
                }
            }
            None if !shift => {
                let ob = mp.add_object();
                ob.keys.entry(frame).or_default().push(q);
                self.selected = Some((uid, ob.id));
            }
            None => {}
        }
    }
}

/// The node's panel: the model, the objects (the selected one's clicks and edge settings),
/// the output.
pub fn panel(ui: &mut egui::Ui, uid: u64, mp: &mut MatteParams, st: &mut MatteUi, frame: i32) -> Option<MatteCmd> {
    let mut cmd = None;
    // no add-on to run the model: one line in place of the model's controls (the model, the
    // Track buttons); the objects already there keep their mattes and their edge settings
    let missing = st.missing();
    if let Some(line) = missing {
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(crate::theme::warn(), line);
            crate::addons_ui::manage_button(ui);
        });
    } else {
        ui.weak(t("Click an object in the viewer (each click a new object with its own settings; Alt+click: more of the selected one, Shift+click: not it), then follow them through the shot. The model runs on this computer's graphics card."));
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "model");
            for (name, label) in adam_matte::MODELS {
                ui.selectable_value(&mut mp.model, name.to_string(), t(label)).on_hover_text(match name {
                    "small" => t("Faster, a little less precise."),
                    _ => t("More precise, a little slower."),
                });
            }
        });
        if let Some(set) = crate::model_files::set(crate::model_files::Kind::Matte, &mp.model) {
            crate::model_files::row(ui, set, t("Model not installed: nothing can be clicked or followed yet."));
        }
        ui.horizontal(|ui| {
            let running = st.run.is_some();
            ui.add_enabled_ui(!running, |ui| {
                if ui.button(t("◀ Track")).on_hover_text(t("From the current frame back to the start of the shot")).clicked() {
                    cmd = Some(MatteCmd::Track(-1));
                }
                if ui.button(t("Track ▶")).on_hover_text(t("From the current frame to the end of the shot")).clicked() {
                    cmd = Some(MatteCmd::Track(1));
                }
                if ui.button(t("◀ Track all ▶")).on_hover_text(t("The whole shot, from the first frame with clicks")).clicked() {
                    cmd = Some(MatteCmd::TrackAll);
                }
            });
            if running && ui.button(t("Stop (Esc)")).clicked() {
                cmd = Some(MatteCmd::Stop);
            }
        });
    }
    if let Some(r) = &st.run {
        ui.label(fill(t("Following… {} frame(s) done"), &[&r.frames]));
    }
    if !st.status.is_empty() {
        let col = if st.error { Color32::from_rgb(240, 110, 90) } else { ui.visuals().weak_text_color() };
        ui.colored_label(col, &st.status);
    }
    // the frames the model doubts: the ones to check, red on the timeline
    let doubts: Vec<i32> = mp.followed().into_iter().filter(|(_, d)| *d).map(|(f, _)| f).collect();
    if !doubts.is_empty() {
        ui.horizontal(|ui| {
            ui.colored_label(DOUBT_COLOR, fill(t("{} doubtful frame(s)"), &[&doubts.len()]))
                .on_hover_text(t("Frames where the model is unsure of its matte (red under the timeline's cache bar): check them first, a click there corrects the following frames."));
            let prev = doubts.iter().rev().find(|f| **f < frame).copied();
            let next = doubts.iter().find(|f| **f > frame).copied();
            // the first doubt before the worst: following goes forward, so a fix there repairs the
            // frames after it (DAVIS, 4 clicks: 0.856 against 0.819 fixing the least sure first)
            let first = doubts.first().copied().filter(|f| *f != frame);
            if ui.add_enabled(first.is_some(), egui::Button::new(t("|◀ First"))).on_hover_text(t("First doubtful frame, the one to fix first: the fix carries to the frames after it (Alt+Shift+Home)")).clicked() {
                cmd = first.map(MatteCmd::Goto);
            }
            if ui.add_enabled(prev.is_some(), egui::Button::new(t("◀ Previous"))).on_hover_text(t("Previous doubtful frame (Alt+Shift+←)")).clicked() {
                cmd = prev.map(MatteCmd::Goto);
            }
            if ui.add_enabled(next.is_some(), egui::Button::new(t("Next ▶"))).on_hover_text(t("Next doubtful frame (Alt+Shift+→)")).clicked() {
                cmd = next.map(MatteCmd::Goto);
            }
        });
    }
    ui.separator();
    // the objects: one chip each, in its clicks' colour
    let selected = st.selected_object(uid, mp);
    if !mp.objects.is_empty() {
        ui.horizontal_wrapped(|ui| {
            crate::guide_ui::label(ui, "objects");
            for (n, ob) in mp.objects.iter().enumerate() {
                let col = OBJECT_COLORS[n % OBJECT_COLORS.len()];
                // its clicks' colour as a dot (readable on the selection's background)
                ui.colored_label(col, "●");
                if ui.selectable_label(selected == Some(ob.id), fill(t("Object {}"), &[&(n + 1)])).clicked() {
                    st.selected = Some((uid, ob.id));
                }
            }
        });
    }
    if let Some(ob) = selected.and_then(|s| mp.object_mut(s)) {
        let here = ob.keys.get(&frame).map_or(0, |p| p.len());
        ui.horizontal(|ui| {
            ui.label(fill(t("Clicks on this frame: {}"), &[&here]));
            if ui.add_enabled(here > 0, egui::Button::new(t("Remove"))).clicked() {
                cmd = Some(MatteCmd::ClearFrame);
            }
            if ui.button(t("Remove this object")).clicked() {
                cmd = Some(MatteCmd::RemoveObject);
            }
        });
        if !ob.keys.is_empty() {
            let keys: Vec<String> = ob.keys.keys().map(|k| k.to_string()).collect();
            ui.weak(fill(t("Key frames: {}"), &[&keys.join(", ")]));
        }
        if object_settings(ui, ob, missing.is_none()) {
            cmd = Some(MatteCmd::Recompute);
        }
        ui.horizontal(|ui| {
            let busy = st.edges.is_some();
            let tip = t("An add-on draws this object's edges again (hair, fine details) on every frame where it has a matte, guided by it: the frames of the Read above, within the in / out marks if set. Correct the object first; a frame clicked again goes back to this computer's model.");
            if ui.add_enabled(!busy, egui::Button::new(t("Refine edges"))).on_hover_text(tip).clicked() {
                cmd = Some(MatteCmd::RefineEdges);
            }
            if busy && ui.button(t("Cancel")).clicked() {
                cmd = Some(MatteCmd::StopEdges);
            }
        });
        if let Some(p) = st.edges_progress() {
            crate::edge_task::bar(ui, &p);
        }
        if !ob.ai_edges.is_empty() {
            ui.weak(fill(t("{} frame(s) with edges drawn again"), &[&ob.ai_edges.len()]));
        }
    }
    ui.separator();
    crate::guide_ui::checkbox(ui, &mut mp.invert, "invert");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "output");
        for (k, name) in MATTE_OUTPUTS.iter().enumerate() {
            ui.selectable_value(&mut mp.output, k as u32, t(name));
        }
    });
    // its own value per output: on when cut out, off while the image goes on (Alpha)
    let (v, default) = match mp.output {
        0 => (Some(&mut mp.decontaminate_alpha), 0.0),
        1 => (Some(&mut mp.decontaminate), 1.0),
        _ => (None, 0.0),
    };
    let mut none = 0.0;
    let enabled = v.is_some();
    ui.add_enabled_ui(enabled, |ui| {
        knob(ui, v.unwrap_or(&mut none), 0.0..=1.0, &t("decontaminate"), default)
            .on_hover_text(t("The edges' colours lose the colour of what was behind them (a branch's edge no longer blue from the sky). Alpha: off by default, the image going on unchanged."));
    });
    ui.separator();
    if ui.button(t("Remove all clicks and mattes")).clicked() {
        cmd = Some(MatteCmd::ClearAll);
    }
    if let Some(ob) = selected.and_then(|s| mp.object(s)).filter(|o| !o.file.is_empty()) {
        ui.weak(fill(t("Mattes kept in {}"), &[&ob.file]));
    }
    cmd
}

/// An object's own edge settings; true when one that changes its computation was changed.
/// `model`: the model is there to compute it again (else those two settings are shown greyed).
fn object_settings(ui: &mut egui::Ui, ob: &mut MatteObject, model: bool) -> bool {
    let tip = t("What a first click takes, of the model's three answers: the whole object, a part of it, or a smaller part (a car's mirror rather than the car). Its clicked frames are computed again; follow the object again for the others.");
    let before = ob.part;
    let mut sky = false;
    ui.add_enabled_ui(model, |ui| {
        ui.horizontal(|ui| {
            ui.label(t("pick")).on_hover_text(tip);
            for (k, name) in ["whole object", "part", "smaller part"].iter().enumerate() {
                ui.selectable_value(&mut ob.part, k as u32, t(name)).on_hover_text(tip);
            }
        });
        sky = ui
            .checkbox(&mut ob.sky, t("sky through branches"))
            .on_hover_text(t("A tree or a plant against the sky: the sky between the branches, filled in by the model, is opened again by colour. Its clicked frames are computed again; follow the object again for the others."))
            .changed();
    });
    let part = ob.part != before;
    knob(ui, &mut ob.choke, -1.0..=1.0, &t("choke"), 0.0).on_hover_text(t("> 0 grows the matte, < 0 shrinks it."));
    knob(ui, &mut ob.softness, 0.0..=1.0, &t("softness"), 1.0).on_hover_text(t("Width of the edge: 0 hard, 1 as computed."));
    knob(ui, &mut ob.edges, 0.0..=1.0, &t("edge detail"), 1.0).on_hover_text(t("Where the object's colours and the rest's mix (branches against the sky, hair), the colours decide: 0 the model's edge only."));
    knob(ui, &mut ob.reach, 0.0..=0.3, &t("reach"), 0.0).on_hover_text(t("How deep inside the object the colours may still open gaps of what is behind it (sky deep in a tree), as a share of the image; 0: along the edge only. Outside the object they only follow its edge."));
    sky || part
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Clicks in a viewer drawn 1:1 over a 400 × 300 image: a click starts an object, Shift +
    /// click marks what is not it, Alt + click adds to it, a new click starts another object,
    /// dragging a point moves it, Ctrl + click on a point removes it (and the object with its
    /// last click); the y is stored up. In a build without the masks add-on the clicks only
    /// show: nothing is added, moved or removed, and a click on a point still selects its object.
    #[test]
    fn viewer_clicks_edit_the_objects() {
        let ctx = egui::Context::default();
        let mut mp = MatteParams::default();
        let st = std::cell::RefCell::new(MatteUi::default());
        let mut run = |mp: &mut MatteParams, events: Vec<egui::Event>, mods: egui::Modifiers| {
            let mut ev = vec![egui::Event::ModifiersChanged(mods)];
            ev.extend(events);
            let mut raw = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(400.0, 300.0))), events: ev, ..Default::default() };
            raw.time = Some(ctx.input(|i| i.time) + 0.1);
            let _ = crate::test_frame(&ctx, raw, |ui| {
                let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(400.0, 300.0));
                let resp = ui.allocate_rect(rect, egui::Sense::click_and_drag());
                st.borrow_mut().viewer(&ctx, &resp, ui.painter(), 9, mp, 7, (400, 300), &|p: Pos2| [p.x, p.y], &|q: [f32; 2]| Pos2::new(q[0], q[1]));
            });
        };
        let click = |run: &mut dyn FnMut(&mut MatteParams, Vec<egui::Event>, egui::Modifiers), mp: &mut MatteParams, p: Pos2, mods: egui::Modifiers| {
            run(mp, vec![egui::Event::PointerMoved(p)], mods);
            run(mp, vec![egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: true, modifiers: mods }], mods);
            run(mp, vec![egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: false, modifiers: mods }], mods);
            run(mp, vec![], egui::Modifiers::NONE);
        };
        let keys = |mp: &MatteParams, o: usize| mp.objects[o].keys.get(&7).cloned().unwrap_or_default();
        run(&mut mp, vec![], egui::Modifiers::NONE);
        // no add-on: the clicks only show
        mp.add_object().keys.entry(7).or_default().push([100.0, 250.0, 1.0]);
        mp.add_object().keys.entry(7).or_default().push([350.0, 20.0, 1.0]);
        let ctrl = egui::Modifiers { ctrl: true, command: true, ..Default::default() };
        click(&mut run, &mut mp, Pos2::new(200.0, 150.0), egui::Modifiers::NONE);
        click(&mut run, &mut mp, Pos2::new(210.0, 150.0), egui::Modifiers { alt: true, ..Default::default() });
        click(&mut run, &mut mp, Pos2::new(350.0, 280.0), ctrl);
        run(&mut mp, vec![egui::Event::PointerMoved(Pos2::new(100.0, 50.0))], egui::Modifiers::NONE);
        run(&mut mp, vec![egui::Event::PointerButton { pos: Pos2::new(100.0, 50.0), button: egui::PointerButton::Primary, pressed: true, modifiers: egui::Modifiers::NONE }], egui::Modifiers::NONE);
        for x in [110.0, 130.0, 150.0] {
            run(&mut mp, vec![egui::Event::PointerMoved(Pos2::new(x, 80.0))], egui::Modifiers::NONE);
        }
        run(&mut mp, vec![egui::Event::PointerButton { pos: Pos2::new(150.0, 80.0), button: egui::PointerButton::Primary, pressed: false, modifiers: egui::Modifiers::NONE }], egui::Modifiers::NONE);
        run(&mut mp, vec![], egui::Modifiers::NONE);
        assert_eq!((mp.objects.len(), keys(&mp, 0), keys(&mp, 1)), (2, vec![[100.0, 250.0, 1.0]], vec![[350.0, 20.0, 1.0]]));
        assert_eq!(st.borrow().selected_object(9, &mp), Some(1));
        click(&mut run, &mut mp, Pos2::new(100.0, 50.0), egui::Modifiers::NONE);
        assert_eq!(st.borrow().selected_object(9, &mp), Some(0));
        // with the model
        mp = MatteParams::default();
        *st.borrow_mut() = MatteUi::with_segmenter(Box::new(mt::DiscSegmenter::default()));
        run(&mut mp, vec![], egui::Modifiers::NONE);
        click(&mut run, &mut mp, Pos2::new(100.0, 50.0), egui::Modifiers::NONE);
        click(&mut run, &mut mp, Pos2::new(300.0, 200.0), egui::Modifiers { shift: true, ..Default::default() });
        click(&mut run, &mut mp, Pos2::new(120.0, 60.0), egui::Modifiers { alt: true, ..Default::default() });
        assert_eq!(mp.objects.len(), 1);
        assert_eq!(keys(&mp, 0), vec![[100.0, 250.0, 1.0], [300.0, 100.0, 0.0], [120.0, 240.0, 1.0]]);
        // a plain click elsewhere: a second object, selected
        click(&mut run, &mut mp, Pos2::new(350.0, 280.0), egui::Modifiers::NONE);
        assert_eq!((mp.objects.len(), mp.objects[1].id), (2, 1));
        assert_eq!(keys(&mp, 1), vec![[350.0, 20.0, 1.0]]);
        assert_eq!(st.borrow().selected_object(9, &mp), Some(1));
        // a click on the first object's point selects it
        click(&mut run, &mut mp, Pos2::new(100.0, 50.0), egui::Modifiers::NONE);
        assert_eq!((mp.objects.len(), st.borrow().selected_object(9, &mp)), (2, Some(0)));
        // a point dragged elsewhere: set where it is let go, the other ones untouched
        run(&mut mp, vec![egui::Event::PointerMoved(Pos2::new(100.0, 50.0))], egui::Modifiers::NONE);
        run(&mut mp, vec![egui::Event::PointerButton { pos: Pos2::new(100.0, 50.0), button: egui::PointerButton::Primary, pressed: true, modifiers: egui::Modifiers::NONE }], egui::Modifiers::NONE);
        for x in [110.0, 130.0, 150.0] {
            run(&mut mp, vec![egui::Event::PointerMoved(Pos2::new(x, 80.0))], egui::Modifiers::NONE);
        }
        assert_eq!(keys(&mp, 0)[0], [100.0, 250.0, 1.0], "set only when let go");
        run(&mut mp, vec![egui::Event::PointerButton { pos: Pos2::new(150.0, 80.0), button: egui::PointerButton::Primary, pressed: false, modifiers: egui::Modifiers::NONE }], egui::Modifiers::NONE);
        run(&mut mp, vec![], egui::Modifiers::NONE);
        assert_eq!(keys(&mp, 0), vec![[150.0, 220.0, 1.0], [300.0, 100.0, 0.0], [120.0, 240.0, 1.0]]);
        assert_eq!(keys(&mp, 1), vec![[350.0, 20.0, 1.0]]);
        // Ctrl + click: the point removed; the second object's last one takes the object away
        let ctrl = egui::Modifiers { ctrl: true, command: true, ..Default::default() };
        click(&mut run, &mut mp, Pos2::new(151.0, 81.0), ctrl);
        assert_eq!(keys(&mp, 0), vec![[300.0, 100.0, 0.0], [120.0, 240.0, 1.0]]);
        click(&mut run, &mut mp, Pos2::new(350.0, 280.0), ctrl);
        assert_eq!(mp.objects.len(), 1);
        click(&mut run, &mut mp, Pos2::new(300.0, 200.0), ctrl);
        click(&mut run, &mut mp, Pos2::new(120.0, 60.0), ctrl);
        assert!(mp.objects.is_empty());
    }

    /// A scene saved in a new folder takes its mattes with it: each object's file is copied
    /// beside it, the node points to them relatively, and the frames read back from there.
    #[test]
    fn saving_moves_the_mattes_beside_the_scene() {
        let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
        let root = std::env::temp_dir().join(format!("gc_matte_save_{}", std::process::id()));
        let old = root.join("data").join("1234.gcmatte");
        let old2 = root.join("data").join("1234_3.gcmatte");
        e.mattes.set(&old, 5, 2, 1, &[1.0, 0.0], None);
        e.mattes.set(&old2, 5, 2, 1, &[0.0, 1.0], None);
        let objects = vec![MatteObject { id: 0, file: old.display().to_string(), ..Default::default() }, MatteObject { id: 3, file: old2.display().to_string(), ..Default::default() }];
        let mp = MatteParams { objects, ..Default::default() };
        let id = e.graph.add("Matte 1", NodeKind::Matte(Box::new(mp)), vec![None], [0.0, 0.0]);
        let uid = e.graph.get(id).unwrap().uid;
        let scene = root.join("shot").join("shot_v001.adam");
        assert!(place_files(&mut e, &scene).is_empty());
        let files: Vec<String> = params(&e, id).unwrap().objects.iter().map(|o| o.file.clone()).collect();
        assert_eq!(files, vec![format!("mattes/Matte_1_{uid:016x}.gcmatte"), format!("mattes/Matte_1_{uid:016x}_3.gcmatte")]);
        e.scene_name = scene.display().to_string();
        for (file, want) in files.iter().zip([vec![1.0, 0.0], vec![0.0, 1.0]]) {
            let path = e.matte_path(file);
            assert_eq!(path, root.join("shot").join(file));
            let (w, h, a) = e.mattes.alpha(&path, 5).expect("matte read beside the scene");
            assert_eq!((w, h, a), (2, 1, want));
        }
        // saved again in the same place: nothing moves
        assert!(place_files(&mut e, &scene).is_empty());
        assert_eq!(params(&e, id).unwrap().objects[0].file, files[0]);
        std::fs::remove_dir_all(&root).ok();
    }

    /// "Refine edges": the object's mattes guide the add-on on the Read's own frame
    /// numbers (its offset taken off), and each result comes back to the timeline frame it was
    /// asked for, marked as drawn by it.
    #[test]
    fn ai_edges_go_to_the_read_frames_and_back() {
        let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
        let root = std::env::temp_dir().join(format!("gc_matte_ai_{}", std::process::id()));
        let file = root.join("obj.gcmatte");
        e.mattes.set(&file, 20, 2, 1, &[1.0, 0.0], None);
        e.mattes.set(&file, 21, 2, 1, &[0.0, 1.0], None);
        let read = NodeKind::Read {
            source: 0,
            path: root.join("plate.####.png").display().to_string(),
            on_missing: adam_engine::MissingFrame::Hold,
            first: None,
            last: None,
            before: adam_engine::OutOfRange::Hold,
            after: adam_engine::OutOfRange::Hold,
            frame_offset: 10,
            psd_layers: Default::default(),
            raw: None,
            exr_space: String::new(),
        };
        let r = e.graph.add("Read 1", read, vec![], [0.0, 0.0]);
        let mp = MatteParams { objects: vec![MatteObject { id: 0, file: file.display().to_string(), ..Default::default() }], ..Default::default() };
        let id = e.graph.add("Matte 1", NodeKind::Matte(Box::new(mp)), vec![Some(r)], [0.0, 0.0]);
        let mut st = MatteUi::default();
        st.start_edges(&mut e, id);
        let guide = st.edges.as_ref().expect("started").guide.clone();
        assert_eq!(guide.mattes.keys().copied().collect::<Vec<_>>(), vec![10, 11]);
        assert_eq!(guide.mattes[&10].2, vec![true, false]);
        guide.out.lock().unwrap().push((11, 2, 1, vec![0.25, 0.75]));
        st.follow_edges(&mut e, &egui::Context::default());
        assert_eq!(e.mattes.alpha(&file, 21), Some((2, 1, vec![0.25, 0.75])));
        assert_eq!(params(&e, id).unwrap().objects[0].ai_edges.iter().copied().collect::<Vec<_>>(), vec![21]);
        // a second run waits for the first
        if st.edges.is_some() {
            st.start_edges(&mut e, id);
            assert!(st.error);
        }
        std::fs::remove_dir_all(&root).ok();
    }

    /// A shot of `n` frames (w × h PNGs, a bright square moving right on a dark ramp) and a
    /// scene in `scene_dir` reading it into a Matte node; returns the engine and the node.
    fn shot_scene(e: &mut Engine, plate: &std::path::Path, scene_dir: &std::path::Path) -> usize {
        let read = NodeKind::Read {
            source: 0,
            path: plate.join("plate.####.png").display().to_string(),
            on_missing: adam_engine::MissingFrame::Hold,
            first: None,
            last: None,
            before: adam_engine::OutOfRange::Hold,
            after: adam_engine::OutOfRange::Hold,
            frame_offset: 0,
            psd_layers: Default::default(),
            raw: None,
            exr_space: String::new(),
        };
        let r = e.graph.add("Read 1", read, vec![], [0.0, 0.0]);
        let id = e.graph.add("Matte 1", NodeKind::Matte(Box::default()), vec![Some(r)], [0.0, 100.0]);
        e.scene_name = scene_dir.join("shot.adam").display().to_string();
        e.resolve_reads();
        e.set_frame(1);
        e.graph.rehash(&e.sources);
        id
    }

    fn png(w: usize, h: usize, rgb: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut enc = png::Encoder::new(&mut out, w as u32, h as u32);
        enc.set_color(png::ColorType::Rgb);
        enc.write_header().unwrap().write_image_data(rgb).unwrap();
        out
    }

    fn write_plate(dir: &std::path::Path, n: i32, w: usize, h: usize) {
        std::fs::create_dir_all(dir).unwrap();
        for f in 1..=n {
            let x0 = 20 + 4 * f as usize;
            let rgb: Vec<u8> = (0..w * h)
                .flat_map(|i| {
                    let (x, y) = (i % w, i / w);
                    if (x0..x0 + 24).contains(&x) && (14..38).contains(&y) { [230, 200, 40] } else { [(x * 60 / w) as u8, 30, 50] }
                })
                .collect();
            std::fs::write(dir.join(format!("plate.{f:04}.png")), png(w, h, &rgb)).unwrap();
        }
    }

    /// Clicks placed by the agent tool and the shot tracked without a window give, byte for
    /// byte, the matte files the panel writes for the same clicks with its Track all button
    /// (both through adam_matte::track, a stand-in for the model here); the Matte node then
    /// renders the matte, and the scene keeps the clicks.
    #[test]
    fn tracking_without_a_window_writes_the_panels_files() {
        let Ok((mut a, _, _)) = adam_render::headless_engine(256) else { return };
        let Ok((mut b, _, _)) = adam_render::headless_engine(256) else { return };
        let root = std::env::temp_dir().join(format!("gc_matte_headless_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (w, h) = (96usize, 64usize);
        write_plate(&root.join("plate"), 5, w, h);
        // without a window: the agent's tools
        let ia = shot_scene(&mut a, &root.join("plate"), &root.join("tool"));
        a.matte_tracking_mut().set_segmenter(Box::new(mt::DiscSegmenter::default()));
        // (the program's view left alone: the other tests of this program share it, and the panel
        // here sees the same plain sRGB)
        a.matte_tracking_mut().keep_view(true);
        let cat = crate::graph_ui::agent_catalog(&a);
        let call = |e: &mut Engine, name: &str, args: serde_json::Value| adam_engine::agent::call(e, &cat, name, &args).unwrap_or_else(|err| panic!("{name}: {err}"));
        let c = call(&mut a, "matte_click", serde_json::json!({"id": ia, "frame": 2, "x": 40, "y": 25}));
        assert_eq!((c["object"].as_u64(), c["clicks"][0]["y"].as_f64()), (Some(0), Some(25.0)));
        let ob = params(&a, ia).unwrap().objects[0].clone();
        assert_eq!(ob.keys.get(&2), Some(&vec![[40.0, (h - 25) as f32, 1.0]]), "kept y up");
        let r = call(&mut a, "matte_track", serde_json::json!({"id": ia, "direction": "all"}));
        assert_eq!((r["ok"].as_bool(), r["keys"].clone(), r["frames_followed"].as_u64()), (Some(true), serde_json::json!([2]), Some(4)), "{r}");
        assert_eq!(r["frames"], serde_json::json!([1, 2, 3, 4, 5]));
        assert_eq!(call(&mut a, "matte_status", serde_json::json!({}))["last"]["frames_followed"], 4);
        // in the window: the panel, the same clicks, Track all
        let ib = shot_scene(&mut b, &root.join("plate"), &root.join("panel"));
        if let NodeKind::Matte(mp) = &mut b.graph.get_mut(ib).unwrap().kind {
            mp.add_object().keys.insert(2, ob.keys[&2].clone());
        }
        let mut st = MatteUi::with_segmenter(Box::new(mt::DiscSegmenter::default()));
        let ctx = egui::Context::default();
        let range = Some((1, 5));
        st.pump(&mut b, &ctx, range);
        st.command(&mut b, ib, MatteCmd::TrackAll, range);
        let t0 = Instant::now();
        while st.pump(&mut b, &ctx, range) {
            assert!(t0.elapsed().as_secs() < 120, "the panel's run never ended: {}", st.status);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        st.pump(&mut b, &ctx, range);
        assert!(!st.error, "{}", st.status);
        let file = |e: &Engine, id: usize| e.matte_path(&params(e, id).unwrap().objects[0].file);
        let (fa, fb) = (file(&a, ia), file(&b, ib));
        assert!(fa.starts_with(root.join("tool").join("mattes")), "{}", fa.display());
        let (da, db) = (std::fs::read(&fa).unwrap(), std::fs::read(&fb).unwrap());
        assert!(da.len() > 8 && da == db, "the files differ: {} and {} bytes", da.len(), db.len());
        assert_eq!(a.mattes.frames(&fa), vec![1, 2, 3, 4, 5]);
        // the node renders the matte: the disc around the click, nothing far from it
        a.set_frame(4);
        let alpha = |e: &mut Engine, x: u32, y: u32| call(e, "pick_pixel", serde_json::json!({"id": ia, "x": x, "y": y}))["value"][3].as_f64().unwrap();
        assert!(alpha(&mut a, 40, 25) > 0.9 && alpha(&mut a, 90, 60) < 0.1);
        // the scene keeps the clicks and names the file beside it
        let back = adam_engine::Graph::from_ron_str(&a.graph.to_ron_string()).unwrap();
        let NodeKind::Matte(mp) = &back.get(ia).unwrap().kind else { panic!("a Matte node") };
        assert_eq!((mp.objects[0].keys.clone(), mp.objects[0].file.clone()), (ob.keys.clone(), params(&a, ia).unwrap().objects[0].file.clone()));
        assert!(mp.objects[0].file.starts_with("mattes/"));
        // clicks removed: their frame's matte goes with them
        let cl = call(&mut a, "matte_clear", serde_json::json!({"id": ia, "frame": 2}));
        assert_eq!(cl["removed_clicks"], 1);
        assert_eq!(a.mattes.frames(&fa), vec![1, 3, 4, 5]);
        assert!(adam_engine::agent::call(&mut a, &cat, "matte_track", &serde_json::json!({"id": ia})).unwrap_err().contains("Click on the object"));
        std::fs::remove_dir_all(&root).ok();
    }

    /// A click removed between two looks of the panel (an agent's matte_clear, then at once
    /// matte_track keys or the Recompute button): the model forgets the object and takes its
    /// clicks anew, so the removed one is no key of its memory any more and the frames after it
    /// follow the click left. Before, the panel forgot only what it had given and the model went
    /// on following the removed click.
    #[test]
    fn the_panel_never_keeps_a_removed_click() {
        let Ok((mut b, _, _)) = adam_render::headless_engine_on(Some(256), Some("cpu")).or_else(|_| adam_render::headless_engine(256)) else { return };
        let root = std::env::temp_dir().join(format!("gc_matte_removed_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (w, h) = (96usize, 64usize);
        write_plate(&root.join("plate"), 5, w, h);
        let id = shot_scene(&mut b, &root.join("plate"), &root.join("panel"));
        if let NodeKind::Matte(mp) = &mut b.graph.get_mut(id).unwrap().kind {
            let o = mp.add_object();
            o.keys.insert(2, vec![[20.0, (h - 20) as f32, 1.0]]);
            o.keys.insert(4, vec![[70.0, (h - 44) as f32, 1.0]]);
        }
        let mut st = MatteUi::with_segmenter(Box::new(mt::DiscSegmenter::default()));
        let ctx = egui::Context::default();
        let range = Some((1, 5));
        let settle = |st: &mut MatteUi, b: &mut Engine| {
            let t0 = Instant::now();
            while st.pump(b, &ctx, range) {
                assert!(t0.elapsed().as_secs() < 120, "the panel's run never ended: {}", st.status);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            st.pump(b, &ctx, range);
            assert!(!st.error, "{}", st.status);
        };
        st.pump(&mut b, &ctx, range);
        st.command(&mut b, id, MatteCmd::TrackAll, range);
        settle(&mut st, &mut b);
        let path = b.matte_path(&params(&b, id).unwrap().objects[0].file);
        let at = |b: &mut Engine, f: i32, x: usize, y: usize| b.mattes.alpha(&path, f).map(|(_, _, a)| a[y * w + x]).unwrap();
        assert!(at(&mut b, 5, 70, 44) > 0.9, "frame 5 follows frame 4's click");
        // frame 4's click removed, the clicked frames computed again before the panel looks
        if let NodeKind::Matte(mp) = &mut b.graph.get_mut(id).unwrap().kind {
            mp.objects[0].keys.remove(&4);
        }
        st.command(&mut b, id, MatteCmd::Recompute, range);
        settle(&mut st, &mut b);
        b.set_frame(2);
        st.command(&mut b, id, MatteCmd::Track(1), range);
        settle(&mut st, &mut b);
        assert!(at(&mut b, 5, 20, 20) > 0.9 && at(&mut b, 5, 70, 44) < 0.1, "frame 5 follows frame 2's click");
        std::fs::remove_dir_all(&root).ok();
    }

    /// A click added while a frame is being computed: the frame keeps the fingerprint of the
    /// clicks it was sent with, not of those found when it comes back (it was not computed from
    /// the new click), so it counts as outdated and is tracked again.
    #[test]
    fn a_frame_in_flight_keeps_the_clicks_it_was_sent_with() {
        let Ok((mut b, _, _)) = adam_render::headless_engine_on(Some(256), Some("cpu")).or_else(|_| adam_render::headless_engine(256)) else { return };
        let root = std::env::temp_dir().join(format!("gc_matte_in_flight_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (w, h) = (96usize, 64usize);
        write_plate(&root.join("plate"), 5, w, h);
        let id = shot_scene(&mut b, &root.join("plate"), &root.join("panel"));
        if let NodeKind::Matte(mp) = &mut b.graph.get_mut(id).unwrap().kind {
            mp.add_object().keys.insert(2, vec![[20.0, (h - 20) as f32, 1.0]]);
        }
        let print = |b: &Engine| {
            let mp = params(b, id).unwrap();
            track::clicks_fingerprint(&mp.model, &mp.objects[0])
        };
        let sent = print(&b);
        let mut st = MatteUi::with_segmenter(Box::new(mt::DiscSegmenter::default()));
        let ctx = egui::Context::default();
        let range = Some((1, 5));
        st.pump(&mut b, &ctx, range);
        st.command(&mut b, id, MatteCmd::TrackAll, range);
        // frame 2's click on its way to the model, not back yet (a pump takes back what is done,
        // then sends)
        if st.in_flight.is_empty() {
            st.pump(&mut b, &ctx, range);
        }
        assert!(!st.in_flight.is_empty(), "a frame sent");
        if let NodeKind::Matte(mp) = &mut b.graph.get_mut(id).unwrap().kind {
            mp.objects[0].keys.insert(4, vec![[70.0, (h - 44) as f32, 1.0]]);
        }
        let now = print(&b);
        assert_ne!(sent, now);
        let t0 = Instant::now();
        while st.pump(&mut b, &ctx, range) {
            assert!(t0.elapsed().as_secs() < 120, "the panel's run never ended: {}", st.status);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        st.pump(&mut b, &ctx, range);
        assert!(!st.error, "{}", st.status);
        let path = b.matte_path(&params(&b, id).unwrap().objects[0].file);
        assert_eq!(b.mattes.clicks(&path, 2), Some(sent), "frame 2 was computed before the new click");
        assert!(b.matte_missing_objects(id, &[2]).iter().any(|(o, f)| *o == 0 && f.contains(&2)), "so it is outdated");
        std::fs::remove_dir_all(&root).ok();
    }
}
