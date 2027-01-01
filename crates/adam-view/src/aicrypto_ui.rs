//! Auto Cryptomatte node: its panel and the model analysing frames in the background.
//!
//! "Analyse" renders the node's input at the frame, hands it to the model's thread
//! (adam_matte::crypto: every prompt, the objects put together) which writes the frame's
//! Cryptomatte file into the node's folder; the node then reads it back (adam_engine::aicrypto).
//! A Cryptomatte node after it picks the objects. One analysis runs at a time, for one node.
//! The model is chosen in the panel among the installed versions or by its folder's path; a path
//! is resolved and checked (aicrypto_model) before the run starts, and one reaching an untrusted
//! network machine is never handed to the model's thread.

use crate::aicrypto_model::{model_ask, ModelAsk};
use crate::i18n::{fill, t};
use crate::knob;
use adam_engine::{AiCryptoParams, Engine, NodeKind, AICRYPTO_LAYER};
use eframe::egui;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};

/// What the panel asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AiCryptoCmd {
    /// The current frame.
    Frame,
    /// Every frame of the timeline's range (else the current one).
    Shot,
    Stop,
    /// A Cryptomatte node after this one, on its layer.
    AddPicker,
    /// The ticked subjects' edges drawn by an add-on, then put into the analysed frames
    /// (aicrypto_hq).
    Refine,
    StopRefine,
}

/// What the model is given for one frame: the node's settings when the analysis was asked for.
#[derive(Clone)]
struct Ask {
    model: String,
    settings: adam_matte::crypto::Settings,
    /// HD edges (adam_matte::hd), when the model has them.
    hd: bool,
}

struct Job {
    uid: u64,
    ask: Ask,
    frame: i32,
    /// The plate's size (the Cryptomatte's).
    size: (usize, usize),
    /// The frame read for the model: width, height, display colours (rgb, y down).
    img: (usize, usize, Vec<f32>),
    /// The frame at the plate's size for the HD edges: display colours, and the plate's own
    /// (linear rgb) for the objects' colours in their edges; when asked and worth it.
    full: Option<(Vec<f32>, Vec<f32>)>,
    file: PathBuf,
    /// The graphics card's free memory when the frame was sent (None: not known).
    gpu_free: Option<u64>,
}

/// The model is let go (its graphics card memory freed) after this long without a frame to
/// analyse: it stays loaded across a shot's frames, not beside the tile pool all session.
const KEEP_LOADED: Duration = Duration::from_secs(20);

enum Msg {
    /// Prompts done (`hd`: the HD edges' squares and objects done) of the frame under way.
    Progress { done: usize, total: usize, hd: bool },
    /// A note for the node's status line (the model on the processor).
    Note { uid: u64, text: String },
    Done { uid: u64, frame: i32, file: PathBuf, result: Result<usize, String>, secs: f32 },
    /// The model was let go: the graphics card memory lent for it can be taken back.
    Unloaded,
}

/// The run under way: one node's frames.
struct Run {
    uid: u64,
    ask: Ask,
    queue: VecDeque<i32>,
    /// The frame being analysed by the model's thread.
    busy: Option<i32>,
    /// Frames analysed (or given up), in all.
    done: usize,
    total: usize,
    /// Prompts of the frame under way: done, in all (the HD edges' steps once `in_hd`).
    prompts: (usize, usize),
    in_hd: bool,
    /// The frame the artist was on: back to it at the end.
    home: i32,
    stopped: bool,
}

#[derive(Default)]
pub struct AiCryptoUi {
    worker: Option<(Sender<Job>, Receiver<Msg>)>,
    run: Option<Run>,
    /// Last message per node.
    status: HashMap<u64, (String, bool)>,
    /// Nodes whose current frame's analysis was made from an input of another size, per
    /// (frame, revision) checked.
    stale: HashMap<u64, ((i32, u64), bool)>,
    /// The models found, looked for again now and then (one installed while Gear Comp runs).
    models: Option<(Instant, Vec<(String, PathBuf)>)>,
    /// The graphics card's free memory, from the window's watch of the card (set before `pump`).
    pub gpu_free: Option<u64>,
    /// The graphics card's memory in all (0: not known).
    pub gpu_total: u64,
    /// Tile pool buffers lent for the model (`Engine::lend_pool`), taken back once it is let go.
    lent: usize,
    /// The free memory last acted on by `keep_room` (one more buffer lent per new measure).
    room_seen: Option<u64>,
    /// Background renders running or waiting in their own process (set before `pump`): the
    /// next frame waits for them, its model and the render would not both fit on the card (the
    /// card's measure lags a render that just started).
    pub renders_active: usize,
    /// The node already told it waits for a background render.
    waiting_said: bool,
    /// The subjects' edges being drawn by an add-on.
    hq: Option<HqState>,
    /// The subjects being put into the frames' files.
    merge: Option<MergeState>,
    /// The top-level objects of each node's current frame (its panel's subjects), per (frame,
    /// revision) read.
    objects: HashMap<u64, ((i32, u64), Vec<String>)>,
    /// The edge model of this computer, on its thread while subjects are drawn.
    edges: Option<crate::aicrypto_hq::EdgesWorker>,
    /// The card's memory held by the helper programs of the Matte node's model and of the
    /// trackers' guide, measured before `pump`.
    pub helpers_held: u64,
    /// Those models are idle (no Matte follow, no tracking under way; set before `pump`).
    pub helpers_idle: bool,
    /// Asked of the window: unload those models (`take_unload`).
    unload_asked: bool,
    /// When they were asked to, in this run.
    unloaded_at: Option<Instant>,
    /// The model is loaded in its thread (a frame was sent to it, and it did not let go yet).
    loaded: bool,
}

/// How long a frame waits once the other models were asked to unload: their helper programs
/// end within it.
const UNLOAD_WAIT: Duration = Duration::from_secs(1);

/// An add-on drawing a node's subjects.
struct HqState {
    uid: u64,
    run: crate::aicrypto_hq::Run,
    frames: Vec<i32>,
    subjects: Vec<String>,
    home: i32,
    t0: Instant,
}

/// The subjects put into a node's frames, one at a time (the frame read at the plate's size for
/// the objects' colours in their edges).
struct MergeState {
    uid: u64,
    queue: VecDeque<i32>,
    total: usize,
    subjects: Vec<String>,
    busy: Option<(i32, PathBuf, Receiver<crate::aicrypto_hq::Merged>)>,
    /// Whose mattes go in (aicrypto_hq::BY_ADDON, BY_HERE); `draw`: drawn here first, by the
    /// edge model of this computer.
    by: &'static str,
    draw: bool,
    home: i32,
    t0: Instant,
    /// Frames with subjects put in, notes and the add-on's end (an error, stopped).
    put: usize,
    notes: Vec<String>,
    end: Option<String>,
}

/// While the model runs, the card keeps at least this share of its memory free: below it, one
/// more pool buffer is lent at each new measure of the card.
const KEEP_FREE_SHARE: f64 = 0.10;

/// One more pool buffer to lend while the model runs: the card's latest measure (`free`, not
/// yet acted on) shows less free than `KEEP_FREE_SHARE` of `total`.
fn needs_more_room(free: Option<u64>, total: u64, seen: Option<u64>) -> bool {
    match free {
        Some(f) if total > 0 && seen != Some(f) => (f as f64) < total as f64 * KEEP_FREE_SHARE,
        _ => false,
    }
}

fn load(model: &mut Option<adam_matte::crypto::Model>, name: &str, gpu: bool) -> anyhow::Result<()> {
    if let Some(line) = crate::addons_ai::crypto_missing() {
        anyhow::bail!("{line}");
    }
    let data = adam_core::platform::data_dir();
    let Some(dir) = adam_matte::crypto::find_model(name, &data) else {
        anyhow::bail!(
            "{}",
            fill(t("Auto Cryptomatte model not installed (a folder models/aicrypto/<version> beside the program or in {})"), &[&data.display()])
        );
    };
    if model.as_ref().is_none_or(|m| m.dir != dir) {
        // the old one freed first: two would not fit on the graphics card
        *model = None;
        *model = Some(adam_matte::crypto::Model::load_on(&dir, gpu)?);
    }
    Ok(())
}

fn analyse(model: &mut Option<adam_matte::crypto::Model>, j: &Job, done: &Sender<Msg>) -> anyhow::Result<usize> {
    // on the graphics card only when it has room for the model beside the tile pool: there, a
    // full card made the driver take it away from Gear Comp
    let gpu = j.gpu_free.is_none_or(|f| f >= adam_matte::crypto::gpu_bytes(j.full.is_some()));
    if model.is_none() && !gpu {
        let free = j.gpu_free.map(crate::gpu_use::gb).unwrap_or_default();
        adam_core::session_log::line("aicrypto", &format!("model on the processor: {free} GB free on the graphics card"));
        let _ = done.send(Msg::Note { uid: j.uid, text: fill(t("Graphics card memory nearly full ({} GB free): the analysis runs on the processor, slower"), &[&free]) });
    }
    load(model, &j.ask.model, gpu)?;
    let m = model.as_mut().expect("loaded");
    let (rw, rh, disp) = &j.img;
    let mut an = adam_matte::crypto::analyse(m, disp, *rw, *rh, &j.ask.settings, &mut |d, n| {
        let _ = done.send(Msg::Progress { done: d, total: n, hd: false });
    })?;
    let (w, h) = j.size;
    if let Some((full, _)) = &j.full {
        if m.has_hd() {
            adam_matte::hd::refine(m, full, w, h, &mut an, &mut |d, n| {
                let _ = done.send(Msg::Progress { done: d, total: n, hd: true });
            })?;
        } else {
            let _ = done.send(Msg::Note { uid: j.uid, text: t("This model has no HD edges: the edges follow its coarse masks").to_string() });
        }
    }
    let (manifest, planes) = an.ranks(w, h, adam_exr::crypto_id);
    drop(an);
    // the objects' own colours in their soft edges (a Cryptomatte node's "edge colours")
    let edges = j.full.as_ref().filter(|_| m.has_hd()).map(|(_, lin)| adam_matte::unmix::edge_deltas(lin, w, h, &planes));
    if let Some(d) = j.file.parent() {
        std::fs::create_dir_all(d)?;
    }
    adam_exr::write_cryptomatte(&j.file, w, h, AICRYPTO_LAYER, &manifest, planes, edges)?;
    Ok(manifest.len() - 1)
}

fn spawn() -> (Sender<Job>, Receiver<Msg>) {
    let (tx, jobs) = channel::<Job>();
    let (done, rx) = channel::<Msg>();
    let _ = std::thread::Builder::new().name("aicrypto".into()).spawn(move || {
        let mut model: Option<adam_matte::crypto::Model> = None;
        loop {
            // a frame to analyse; the model let go after KEEP_LOADED without one
            let j = match jobs.recv_timeout(KEEP_LOADED) {
                Ok(j) => j,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if model.take().is_some() {
                        let _ = done.send(Msg::Unloaded);
                    }
                    match jobs.recv() {
                        Ok(j) => j,
                        Err(_) => break,
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            };
            let t0 = Instant::now();
            // a panic (a model answering in an unexpected way) fails this frame, not the thread
            let result = match adam_core::panics::recoverable(|| analyse(&mut model, &j, &done)) {
                Ok(r) => r.map_err(|e| format!("{e:#}")),
                Err(p) => {
                    if model.take().is_some() {
                        let _ = done.send(Msg::Unloaded);
                    }
                    Err(p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "the model failed".into()))
                }
            };
            let _ = done.send(Msg::Done { uid: j.uid, frame: j.frame, file: j.file, result, secs: t0.elapsed().as_secs_f32() });
        }
    });
    (tx, rx)
}

impl AiCryptoUi {
    /// The run under way, for its bar under the node in the graph (as the AI masks'): node,
    /// progress 0..1 (the frames done, the frame under way by its prompts), label.
    pub fn progress(&self, e: &Engine) -> Option<(usize, f32, String)> {
        if let Some(h) = &self.hq {
            let s = h.run.snapshot();
            let id = node_of(e, h.uid)?;
            let (k, n) = s.subject;
            let inner = s.mask.as_ref().map_or(0.0, |m| m.frac);
            let frac = if n > 0 { ((k.max(1) - 1) as f32 + inner) / n as f32 } else { 0.0 };
            let what = s.mask.as_ref().map(crate::edge_task::label).unwrap_or_default();
            return Some((
                id,
                frac.clamp(0.0, 1.0),
                format!(
                    "{}  {}%  {}  {what}",
                    t("Subject edges"),
                    (frac * 100.0) as u32,
                    fill(t("subject {} of {} ({})"), &[&k.max(1), &n, &s.name])
                ),
            ));
        }
        if let Some(m) = &self.merge {
            let id = node_of(e, m.uid)?;
            let done = m.total - m.queue.len() - usize::from(m.busy.is_some());
            let frac = done as f32 / m.total.max(1) as f32;
            let what = if m.draw { t("drawing them: frame {} of {}") } else { t("putting them in: frame {} of {}") };
            return Some((id, frac, format!("{}  {}", t("Subject edges"), fill(what, &[&(done + 1).min(m.total), &m.total]))));
        }
        let r = self.run.as_ref()?;
        let id = node_of(e, r.uid)?;
        let total = r.total.max(1) as f32;
        let (pd, pn) = r.prompts;
        let part = if r.busy.is_some() { r.part() } else { 0.0 };
        let frac = ((r.done as f32 + part) / total).clamp(0.0, 1.0);
        let what = match r.busy {
            Some(f) if pn > 0 && r.in_hd => fill(t("frame {}, HD edges {} of {}"), &[&f, &pd, &pn]),
            Some(f) if pn > 0 => fill(t("frame {}, object {} of {}"), &[&f, &pd, &pn]),
            Some(f) => fill(t("frame {}, loading the model…"), &[&f]),
            None => String::new(),
        };
        let frames = if r.total > 1 { format!("  ({}/{})", (r.done + 1).min(r.total), r.total) } else { String::new() };
        Some((id, frac, format!("{}  {}%  {what}{frames}", t("Auto Cryptomatte"), (frac * 100.0) as u32)))
    }
}

impl Run {
    /// Share of the frame under way done: its prompts, then its HD edges (most of the time when
    /// asked).
    fn part(&self) -> f32 {
        let (d, n) = self.prompts;
        let p = if n > 0 { d as f32 / n as f32 } else { 0.0 };
        match (self.ask.hd, self.in_hd) {
            (false, _) => p,
            (true, false) => 0.2 * p,
            (true, true) => 0.2 + 0.8 * p,
        }
    }
}

fn node_of(e: &Engine, uid: u64) -> Option<usize> {
    e.graph.ids().find(|&i| e.graph.get(i).is_some_and(|n| n.uid == uid && matches!(n.kind, NodeKind::AiCryptomatte(_))))
}

fn params_mut(e: &mut Engine, id: usize) -> Option<&mut AiCryptoParams> {
    match e.graph.get_mut(id).map(|n| &mut n.kind) {
        Some(NodeKind::AiCryptomatte(ap)) => Some(ap),
        _ => None,
    }
}

/// A revision never given before: the node's images are never taken from the cache of
/// another content.
fn next_rev() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static REV: AtomicU64 = AtomicU64::new(0);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
    REV.fetch_max(now, Ordering::Relaxed);
    REV.fetch_add(1, Ordering::Relaxed) + 1
}

/// The node's own folder, beside its scene (named by the node's uid alone, so a renamed node
/// keeps it).
fn folder_name(uid: u64) -> String {
    format!("aicrypto/{uid:016x}")
}

/// The node's own folder for the scene as it is: beside it, or in the data folder until it is
/// saved.
fn own_dir(e: &Engine, uid: u64) -> String {
    match e.scene_dir() {
        Some(_) => folder_name(uid),
        None => adam_core::platform::data_dir().join(folder_name(uid)).display().to_string(),
    }
}

/// Copies the listed frames' files from folder `from` into `to`; the frames whose file is missing.
fn copy_frames(from: &Path, to: &Path, frames: impl Iterator<Item = i32>) -> std::io::Result<Vec<i32>> {
    std::fs::create_dir_all(to)?;
    let mut missing = Vec::new();
    for f in frames {
        let src = from.join(format!("{f}.exr"));
        if src.is_file() {
            std::fs::copy(&src, to.join(format!("{f}.exr")))?;
            // the high-quality subjects' files of the frame go with it
            for rel in crate::aicrypto_hq::companions(from, f) {
                let dst = to.join(&rel);
                if let Some(d) = dst.parent() {
                    std::fs::create_dir_all(d)?;
                }
                std::fs::copy(from.join(&rel), dst)?;
            }
        } else {
            missing.push(f);
        }
    }
    Ok(missing)
}

/// Before the scene is written to `scene` (call it before the scene's name changes): each AI
/// Cryptomatte's folder goes beside it (`aicrypto/`), copied there when it was elsewhere, so the
/// scene and its Cryptomattes travel together (farm, other workstations). A folder that could not
/// be copied keeps being read where it is.
pub fn place_files(e: &mut Engine, scene: &Path) -> Vec<String> {
    let mut errors = Vec::new();
    let Some(dir) = scene.parent() else { return errors };
    let nodes: Vec<(usize, u64, AiCryptoParams)> = e
        .graph
        .ids()
        .filter_map(|i| {
            let n = e.graph.get(i)?;
            let NodeKind::AiCryptomatte(ap) = &n.kind else { return None };
            (!ap.dir.is_empty()).then(|| (i, n.uid, AiCryptoParams::clone(ap)))
        })
        .collect();
    for (id, uid, ap) in nodes {
        let from = PathBuf::from(e.resolve_path(&ap.dir));
        let rel = folder_name(uid);
        let to = dir.join(&rel);
        if adam_engine::paths::key(&from.to_string_lossy()) != adam_engine::paths::key(&to.to_string_lossy()) {
            match copy_frames(&from, &to, ap.frames.iter().copied()) {
                Ok(missing) if !missing.is_empty() => errors.push(fill(t("{}: frame(s) {} analysed but their file is missing"), &[&from.display(), &missing.iter().map(i32::to_string).collect::<Vec<_>>().join(", ")])),
                Ok(_) => {}
                Err(err) => {
                    // read where it is, by its full path
                    errors.push(format!("{}: {err}", to.display()));
                    if let Some(p) = params_mut(e, id) {
                        p.dir = from.display().to_string();
                    }
                    continue;
                }
            }
        }
        if let Some(p) = params_mut(e, id) {
            p.dir = rel;
        }
    }
    errors
}

impl AiCryptoUi {
    fn models(&mut self) -> &[(String, PathBuf)] {
        if self.models.as_ref().is_none_or(|(at, _)| at.elapsed().as_secs() > 10) {
            self.models = Some((Instant::now(), adam_matte::crypto::models(&adam_core::platform::data_dir())));
        }
        &self.models.as_ref().expect("set").1
    }

    /// An analysis is under way (one at a time).
    pub fn busy(&self) -> bool {
        self.run.is_some() || self.hq.is_some() || self.merge.is_some()
    }

    /// The last message of a node (its status line), and whether it is an error.
    pub fn status_of(&self, uid: u64) -> Option<&(String, bool)> {
        self.status.get(&uid)
    }

    fn say(&mut self, uid: u64, text: impl Into<String>, error: bool) {
        self.status.insert(uid, (text.into(), error));
    }

    /// Runs the panel's command. Frame / Shot: the node's model read by `aicrypto_model::model_ask`;
    /// a refused path says why on the node's status line and starts nothing.
    pub fn command(&mut self, e: &mut Engine, id: usize, c: AiCryptoCmd, range: Option<(i32, i32)>) -> Option<usize> {
        let node = e.graph.get(id)?;
        let uid = node.uid;
        match c {
            AiCryptoCmd::Frame | AiCryptoCmd::Shot => {
                // no add-on to run the model: said on the node's status line, nothing started
                if let Some(line) = crate::addons_ai::crypto_missing() {
                    self.say(uid, line, true);
                    return None;
                }
                if self.busy() {
                    return None;
                }
                let NodeKind::AiCryptomatte(ap) = &node.kind else { return None };
                // a name or an accepted path goes on as the node's model; a refused one starts nothing (the field stays as it is)
                let model = match model_ask(&ap.model, |p| e.resolve_path(p)) {
                    ModelAsk::Name(m) | ModelAsk::Path(m) => m,
                    ModelAsk::Refused { host } => {
                        self.say(uid, fill(t("The machine {} is not a trusted share (Settings › Paths): analysis not started"), &[&host]), true);
                        return None;
                    }
                };
                let ask =
                    Ask { model, settings: adam_matte::crypto::Settings { threshold: ap.threshold, english: ap.english, ..Default::default() }, hd: ap.hd };
                let f = e.graph.frame;
                let (a, b) = match (c, range) {
                    (AiCryptoCmd::Shot, Some((a, b))) => (a.min(b), a.max(b)),
                    _ => (f, f),
                };
                self.run = Some(Run { uid, ask, queue: (a..=b).collect(), busy: None, done: 0, total: (b - a + 1) as usize, prompts: (0, 0), in_hd: false, home: f, stopped: false });
                self.status.remove(&uid);
                None
            }
            AiCryptoCmd::Stop => {
                if let Some(r) = self.run.as_mut().filter(|r| r.uid == uid) {
                    r.queue.clear();
                    r.stopped = true;
                }
                None
            }
            AiCryptoCmd::AddPicker => {
                let pos = node.pos;
                let kind = NodeKind::Cryptomatte {
                    layer: AICRYPTO_LAYER.into(),
                    selection: vec![],
                    matte_only: false,
                    preview: true,
                    strokes: vec![],
                    edge_colours: true,
                };
                let n = e.graph.add("Cryptomatte", kind, vec![Some(id)], [pos[0], pos[1] + 90.0]);
                e.graph.rehash(&e.sources);
                Some(n)
            }
            AiCryptoCmd::Refine => {
                if !self.busy() {
                    self.refine(e, id);
                }
                None
            }
            AiCryptoCmd::StopRefine => {
                if let Some(h) = self.hq.as_ref().filter(|h| h.uid == uid) {
                    h.run.cancel();
                }
                if let Some(m) = self.merge.as_mut().filter(|m| m.uid == uid) {
                    m.queue.clear();
                }
                None
            }
        }
    }

    /// "Refine the subjects": the ticked subjects of the analysed frames (within the in /
    /// out marks if set) drawn by an add-on from the frames of the Read above; then put
    /// in. With no subject ticked, the frames go back to the analysis.
    fn refine(&mut self, e: &mut Engine, id: usize) {
        let Some(node) = e.graph.get(id).cloned() else { return };
        let uid = node.uid;
        let NodeKind::AiCryptomatte(ap) = &node.kind else { return };
        if ap.frames.is_empty() || ap.dir.is_empty() {
            return self.say(uid, t("Analyse a frame first: the subjects come from the analysis."), true);
        }
        let (a, b) = e.graph.in_out.unwrap_or((i32::MIN, i32::MAX));
        let mut frames: Vec<i32> = ap.frames.iter().copied().filter(|f| (a..=b).contains(f)).collect();
        if frames.is_empty() {
            frames = ap.frames.iter().copied().collect();
        }
        let subjects = ap.subjects.clone();
        let home = e.graph.frame;
        let by = if ap.server_edges { crate::aicrypto_hq::BY_ADDON } else { crate::aicrypto_hq::BY_HERE };
        if subjects.is_empty() {
            // nothing to draw: the frames go back to the analysis
            self.start_merge(uid, frames, subjects, home, Vec::new(), None, by, false);
            return;
        }
        if !ap.server_edges {
            // the edge model of this computer needs the add-on too (another add-on's task does not)
            if let Some(line) = crate::addons_ai::edges_missing() {
                return self.say(uid, line, true);
            }
            // drawn here, one frame after the other, by the edge model of this computer
            let Some(model) = adam_matte::birefnet::find(&adam_core::platform::data_dir()) else {
                return self.say(
                    uid,
                    fill(t("Edge model not installed (models/birefnet/{} beside the program or in the data folder)"), &[&adam_matte::birefnet::FILE]),
                    true,
                );
            };
            if self.edges.is_none() {
                self.edges = Some(crate::aicrypto_hq::EdgesWorker::spawn(model));
            }
            adam_core::session_log::line(
                "aicrypto",
                &format!("high-quality subjects (this computer): {} subject(s) on {} frame(s)", subjects.len(), frames.len()),
            );
            self.start_merge(uid, frames, subjects, home, Vec::new(), None, by, true);
            return;
        }
        if !crate::edge_task::available() {
            return self.say(uid, crate::edge_task::no_addon(), true);
        }
        // the Read the picture comes from (the first inputs up), at the Cryptomatte's framing
        let input = node.inputs.first().copied().flatten();
        let mut at = input;
        let (read, path, offset) = loop {
            let Some((i, n)) = at.and_then(|i| e.graph.get(i).map(|n| (i, n))) else {
                return self.say(uid, t("The subjects' edges need a Read above the Auto Cryptomatte."), true);
            };
            if let NodeKind::Read { path, frame_offset, .. } = &n.kind {
                break (i, path.clone(), *frame_offset);
            }
            at = n.inputs.first().copied().flatten();
        };
        let (rw, rh) = e.graph.size(read, &e.sources);
        let (w, h) = input.map(|i| e.graph.size(i, &e.sources)).unwrap_or((0, 0));
        if w == 0 || h == 0 || rw == 0 || rh == 0 || ((rw as f64 / rh as f64) / (w as f64 / h as f64) - 1.0).abs() > 0.005 {
            return self.say(uid, t("The subjects' edges need the Read's picture, not cropped, above the Auto Cryptomatte."), true);
        }
        let still = !adam_engine::is_timeline_read(&path);
        if still {
            frames.truncate(1);
        }
        let dir = PathBuf::from(e.resolve_path(&ap.dir));
        let spec = crate::aicrypto_hq::Spec {
            read_path: path,
            offset,
            still,
            dir,
            frames: frames.clone(),
            subjects: subjects.clone(),
            long: w.max(h) as usize,
        };
        adam_core::session_log::line("aicrypto", &format!("high-quality subjects: {} subject(s) on {} frame(s)", subjects.len(), frames.len()));
        self.hq = Some(HqState { uid, run: crate::aicrypto_hq::Run::start(spec), frames, subjects, home, t0: Instant::now() });
        self.say(uid, t("The add-on draws the subjects' edges: you can keep working."), false);
    }

    #[allow(clippy::too_many_arguments)]
    fn start_merge(
        &mut self,
        uid: u64,
        frames: Vec<i32>,
        subjects: Vec<String>,
        home: i32,
        notes: Vec<String>,
        end: Option<String>,
        by: &'static str,
        draw: bool,
    ) {
        let total = frames.len();
        self.merge =
            Some(MergeState { uid, queue: frames.into(), total, subjects, busy: None, by, draw, home, t0: Instant::now(), put: 0, notes, end });
    }

    /// The add-on's end followed: its subjects then put in.
    fn follow_hq(&mut self) {
        let Some(h) = &self.hq else { return };
        let s = h.run.snapshot();
        let Some(done) = s.done else { return };
        let h = self.hq.take().expect("followed");
        let end = done.err();
        adam_core::session_log::line(
            "aicrypto",
            &format!(
                "high-quality subjects: add-on done in {:.0} s{}",
                h.t0.elapsed().as_secs_f32(),
                end.as_ref().map(|e| format!(" ({e})")).unwrap_or_default()
            ),
        );
        self.start_merge(h.uid, h.frames, h.subjects, h.home, s.notes, end, crate::aicrypto_hq::BY_ADDON, false);
    }

    /// One frame's subjects put in at a time: the frame read at the plate's size on this
    /// thread, the rest on another one; true when a file changed.
    fn step_merge(&mut self, e: &mut Engine) -> bool {
        let Some(m) = self.merge.as_mut() else { return false };
        let uid = m.uid;
        let Some(id) = node_of(e, uid) else {
            self.merge = None;
            return false;
        };
        if let Some((f, file, rx)) = &m.busy {
            let (f, file) = (*f, file.clone());
            match rx.try_recv() {
                Err(TryRecvError::Empty) => return false,
                Ok(Ok((n, kept))) => {
                    m.busy = None;
                    if n > 0 {
                        m.put += 1;
                    }
                    for k in kept {
                        if !m.notes.contains(&k) {
                            m.notes.push(k);
                        }
                    }
                    e.aicrypto_reload(&file);
                    if let Some(ap) = params_mut(e, id) {
                        ap.rev = next_rev();
                    }
                    return true;
                }
                Ok(Err(err)) => {
                    m.busy = None;
                    m.queue.clear();
                    m.end = Some(fill(t("Frame {}: {}"), &[&f, &err]));
                }
                Err(TryRecvError::Disconnected) => {
                    m.busy = None;
                    m.queue.clear();
                    m.end = Some(t("The subjects could not be put in.").to_string());
                }
            }
        }
        let Some(frame) = m.queue.pop_front() else {
            // over: back to the artist's frame, what happened told
            let m = self.merge.take().expect("merging");
            if e.graph.frame != m.home {
                e.set_frame(m.home);
            }
            let mut text = if m.subjects.is_empty() {
                fill(t("Back to the analysis on {} frame(s)"), &[&m.total])
            } else {
                fill(t("Subjects put in on {} frame(s) ({} s)"), &[&m.put, &format!("{:.0}", m.t0.elapsed().as_secs_f32())])
            };
            for n in &m.notes {
                text += &format!(" · {n}");
            }
            let error = m.end.is_some();
            if let Some(end) = m.end {
                text = format!("{end} · {text}");
            }
            self.say(uid, text, error);
            return false;
        };
        let Some(file) = e.aicrypto_file(id, frame) else { return false };
        if !file.is_file() {
            return false;
        }
        let input = e.graph.get(id).and_then(|n| n.inputs.first().copied().flatten());
        let (subjects, by, draw) = (m.subjects.clone(), m.by, m.draw);
        // the plate at its own size: for the objects' colours in their edges (linear), for the
        // edge model (display colours)
        let plate = input.and_then(|input| {
            if e.graph.frame != frame {
                e.set_frame(frame);
            }
            let (fw, fh, fpx) = e.read_level(input, 0);
            (fw > 0 && fh > 0).then(|| {
                let lin = fpx.iter().flat_map(|c| [c[0], c[1], c[2]]).collect::<Vec<f32>>();
                let disp = draw.then(|| adam_matte::image::display_frame(&fpx));
                (fw as usize, fh as usize, lin, disp)
            })
        });
        let (tx, rx) = channel();
        if draw {
            let Some((fw, fh, lin, Some(disp))) = plate else {
                m.queue.clear();
                m.end = Some(fill(t("Frame {}: the input is empty"), &[&frame]));
                return false;
            };
            let job = crate::aicrypto_hq::DrawJob { file: file.clone(), frame, subjects, disp: (fw, fh, disp), lin: Some((fw, fh, lin)), reply: tx };
            if !self.edges.as_ref().is_some_and(|w| w.send(job)) {
                if let Some(m) = self.merge.as_mut() {
                    m.queue.clear();
                    m.end = Some(t("The edge model stopped unexpectedly.").to_string());
                }
                self.edges = None;
                return false;
            }
        } else {
            let lin = plate.map(|(fw, fh, lin, _)| (fw, fh, lin));
            let f2 = file.clone();
            let _ = std::thread::Builder::new().name("aicrypto-subjects".into()).spawn(move || {
                let r = adam_core::panics::recoverable(|| crate::aicrypto_hq::merge(&f2, frame, by, &subjects, lin))
                    .unwrap_or_else(|_| Err(t("The subjects could not be put in.").to_string()));
                let _ = tx.send(r);
            });
        }
        if let Some(m) = self.merge.as_mut() {
            m.busy = Some((frame, file, rx));
        }
        false
    }

    /// Results stored, the next frame sent; true while something goes on (repaint).
    pub fn pump(&mut self, e: &mut Engine) -> bool {
        let mut changed = false;
        let mut lost = false;
        if let Some((_, rx)) = &self.worker {
            let mut msgs = Vec::new();
            loop {
                match rx.try_recv() {
                    Ok(m) => msgs.push(m),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        lost = true;
                        break;
                    }
                }
            }
            for m in msgs {
                changed |= self.receive(e, m);
            }
        }
        if lost {
            // the model's thread is gone (its memory with it): a new one for the next analysis
            self.worker = None;
            self.loaded = false;
            self.give_back(e);
            if let Some(r) = self.run.take() {
                self.say(r.uid, t("The analysis stopped unexpectedly."), true);
            }
        }
        if changed {
            e.graph.rehash(&e.sources);
        }
        if self.run.as_ref().is_some_and(|r| r.busy.is_none()) {
            if self.renders_active > 0 {
                if !self.waiting_said {
                    self.waiting_said = true;
                    if let Some(uid) = self.run.as_ref().map(|r| r.uid) {
                        self.say(uid, t("Waiting for the background render to finish (both would not fit on the graphics card)…"), false);
                    }
                    adam_core::session_log::line("aicrypto", "analysis waiting for the background render(s) to finish");
                }
            } else {
                self.waiting_said = false;
                self.send_next(e);
            }
        }
        self.follow_hq();
        if self.edges.as_ref().is_some_and(|w| w.unloaded()) {
            self.give_back(e);
        }
        if self.step_merge(e) {
            e.graph.rehash(&e.sources);
            changed = true;
        }
        self.keep_room(e);
        self.check_stale(e);
        changed || self.busy()
    }

    /// While the model runs or stays loaded (some of the pool lent to it): when the card fills
    /// all the same (the model took more than `GPU_BYTES` said, or the window's own images
    /// grew), one more pool buffer is lent at each new measure, so the card never runs full: a
    /// full card makes the graphics driver take it away from Gear Comp.
    fn keep_room(&mut self, e: &mut Engine) {
        if self.lent == 0 && self.run.as_ref().is_none_or(|r| r.busy.is_none()) {
            self.room_seen = None;
            return;
        }
        if !needs_more_room(self.gpu_free, self.gpu_total, self.room_seen) {
            return;
        }
        self.room_seen = self.gpu_free;
        let (before, _) = e.pool_lent();
        let after = e.lend_pool(before + 1);
        if after > before {
            self.lent += after - before;
            adam_core::session_log::line(
                "aicrypto",
                &format!("card almost full while the model runs ({} GB free): {} GB more of the tile pool lent", crate::gpu_use::gb(self.gpu_free.unwrap_or(0)), crate::gpu_use::gb((after - before) as u64 * e.pool_slice_bytes())),
            );
        }
    }

    /// The tile pool buffers lent for the model, taken back.
    fn give_back(&mut self, e: &mut Engine) {
        self.room_seen = None;
        if self.lent > 0 {
            let (now, _) = e.pool_lent();
            e.lend_pool(now.saturating_sub(self.lent));
            adam_core::session_log::line("aicrypto", "tile pool taken back from the model");
            self.lent = 0;
        }
    }

    /// Room on the graphics card for the model beside the tile pool: when the card has less
    /// free than the model takes and what keeps the card under the "almost full" warning,
    /// pool buffers are lent (their tiles computed again when needed) until it has.
    /// Returns the card's free memory counting them.
    fn make_room(&mut self, e: &mut Engine, hd: bool) -> Option<u64> {
        self.make_room_for(e, adam_matte::crypto::gpu_bytes(hd))
    }

    /// `make_room` for a model taking `bytes` on the card.
    fn make_room_for(&mut self, e: &mut Engine, bytes: u64) -> Option<u64> {
        let free = self.gpu_free?;
        let slice = e.pool_slice_bytes().max(1);
        let need = (bytes + (self.gpu_total as f64 * (1.0 - crate::gpu_use::FULL_SHARE)) as u64).saturating_sub(free);
        if need == 0 || self.lent > 0 {
            return Some(free + self.lent as u64 * slice);
        }
        let (before, _) = e.pool_lent();
        let after = e.lend_pool(before + need.div_ceil(slice) as usize);
        self.lent = after.saturating_sub(before);
        if self.lent > 0 {
            adam_core::session_log::line("aicrypto", &format!("{} GB of the tile pool lent to the model ({} GB free on the card)", crate::gpu_use::gb(self.lent as u64 * slice), crate::gpu_use::gb(free)));
        }
        Some(free + self.lent as u64 * slice)
    }

    fn receive(&mut self, e: &mut Engine, m: Msg) -> bool {
        if let Msg::Unloaded = m {
            self.loaded = false;
            self.give_back(e);
            return false;
        }
        let Some(r) = self.run.as_mut() else { return false };
        match m {
            Msg::Progress { done, total, hd } => {
                r.prompts = (done, total);
                r.in_hd = hd;
                false
            }
            Msg::Note { uid, text } => {
                self.say(uid, text, false);
                false
            }
            Msg::Unloaded => false,
            Msg::Done { uid, frame, file, result, secs } => {
                r.busy = None;
                r.done += 1;
                let Some(id) = node_of(e, uid) else {
                    // the node is gone: so is its run
                    let _ = std::fs::remove_file(&file);
                    self.finish(e);
                    return false;
                };
                match result {
                    Ok(n) => {
                        // the scene saved elsewhere meanwhile: the file goes to the node's folder now
                        let target = e.aicrypto_file(id, frame).unwrap_or_else(|| file.clone());
                        let placed = if adam_engine::paths::key(&target.to_string_lossy()) != adam_engine::paths::key(&file.to_string_lossy()) {
                            target.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|_| std::fs::copy(&file, &target).map(|_| ()))
                        } else {
                            Ok(())
                        };
                        if let Err(err) = placed {
                            self.say(uid, format!("{}: {err}", target.display()), true);
                            return false;
                        }
                        if let Some(ap) = params_mut(e, id) {
                            ap.frames.insert(frame);
                            ap.rev = next_rev();
                        }
                        // the subjects drawn on the frame's earlier analysis no longer fit it
                        crate::aicrypto_hq::forget_frame(&target, frame);
                        e.aicrypto_reload(&target);
                        let stopped = self.run.as_ref().is_some_and(|r| r.stopped);
                        let text = fill(t("Frame {}: {} object(s) found ({} s)"), &[&frame, &n, &format!("{secs:.1}")]);
                        self.say(uid, if stopped { format!("{text} · {}", t("stopped")) } else { text }, false);
                        if self.run.as_ref().is_some_and(|r| r.queue.is_empty()) {
                            self.finish(e);
                        }
                        true
                    }
                    Err(err) => {
                        self.say(uid, err, true);
                        self.finish(e);
                        false
                    }
                }
            }
        }
    }

    /// Whether the window is asked to unload the Matte node's model and the trackers' guide (they
    /// load again at their next use): asked once per run, when their helper programs hold the
    /// card's memory this model needs.
    pub fn take_unload(&mut self) -> bool {
        std::mem::take(&mut self.unload_asked)
    }

    /// The run is over: back to the artist's frame.
    fn finish(&mut self, e: &mut Engine) {
        self.unloaded_at = None;
        if let Some(r) = self.run.take() {
            if e.graph.frame != r.home {
                e.set_frame(r.home);
            }
        }
    }

    fn send_next(&mut self, e: &mut Engine) {
        let Some(r) = self.run.as_mut() else { return };
        let uid = r.uid;
        let Some(id) = node_of(e, uid) else {
            self.run = None;
            return;
        };
        let Some(frame) = r.queue.pop_front() else {
            self.finish(e);
            return;
        };
        let Some(input) = e.graph.get(id).and_then(|n| n.inputs.first().copied().flatten()) else {
            self.say(uid, t("Connect an image to the Auto Cryptomatte node."), true);
            self.finish(e);
            return;
        };
        // the node's own folder: a pasted or duplicated node takes the files it came with into
        // one of its own, rather than writing into the original's
        let own = own_dir(e, uid);
        let current = params_mut(e, id).map(|ap| (ap.dir.clone(), ap.frames.clone())).unwrap_or_default();
        if current.0 != own {
            if !current.0.is_empty() {
                let from = PathBuf::from(e.resolve_path(&current.0));
                let _ = copy_frames(&from, Path::new(&e.resolve_path(&own)), current.1.iter().copied());
            }
            if let Some(ap) = params_mut(e, id) {
                ap.dir = own;
                ap.rev = next_rev();
            }
        }
        let Some(file) = e.aicrypto_file(id, frame) else { return };
        if e.graph.frame != frame {
            e.set_frame(frame);
        }
        // the model looks at 1008²: the frame read at the level of the pyramid near 2048 long
        let (w, h) = e.graph.size(input, &e.sources);
        let level = adam_engine::matte::read_level_for(w, h, 2048);
        let (rw, rh, px) = e.read_level(input, level);
        let Some(r) = self.run.as_mut() else { return };
        if rw == 0 || rh == 0 || w == 0 || h == 0 {
            r.done += 1;
            self.say(uid, fill(t("Frame {}: the input is empty"), &[&frame]), true);
            return;
        }
        let disp = adam_matte::image::display_frame(&px);
        drop(px);
        // the HD edges cut at the plate's own size: the frame read whole
        let full = (r.ask.hd && adam_matte::hd::worth(w as usize, h as usize)).then(|| {
            let (fw, fh, fpx) = e.read_level(input, 0);
            ((fw, fh) == (w, h)).then(|| {
                let disp = adam_matte::image::display_frame(&fpx);
                let lin = fpx.iter().flat_map(|c| [c[0], c[1], c[2]]).collect::<Vec<f32>>();
                (disp, lin)
            })
        });
        let full = full.flatten();
        let Some(r) = self.run.as_mut() else { return };
        let ask = r.ask.clone();
        let mut gpu_free = self.make_room(e, full.is_some());
        // The Matte node's model and the trackers' guide
        // wait in helper programs of their own, holding the card's memory this model needs.
        // Idle, they are asked to unload (they load again at their next use), and the frame goes
        // a moment later, once their programs have ended; the card's measure lags them.
        let need = adam_matte::crypto::gpu_bytes(full.is_some());
        if let Some(f) = gpu_free.filter(|f| !self.loaded && *f < need && f + self.helpers_held >= need) {
            match self.unloaded_at {
                None if self.helpers_idle => {
                    self.unload_asked = true;
                    self.unloaded_at = Some(Instant::now());
                    adam_core::session_log::line(
                        "aicrypto",
                        &format!("the Matte and tracking models unloaded: their helper programs held {} GB the model needs ({} GB free)", crate::gpu_use::gb(self.helpers_held), crate::gpu_use::gb(f)),
                    );
                    self.say(uid, t("Room made on the graphics card: the Matte and tracking models are unloaded (they load again when used)."), false);
                    if let Some(r) = self.run.as_mut() {
                        r.queue.push_front(frame);
                    }
                    return;
                }
                Some(at) if at.elapsed() < UNLOAD_WAIT => {
                    if let Some(r) = self.run.as_mut() {
                        r.queue.push_front(frame);
                    }
                    return;
                }
                Some(_) => gpu_free = Some(f + self.helpers_held),
                None => {}
            }
        }
        let job = Job { uid, ask, frame, size: (w as usize, h as usize), img: (rw as usize, rh as usize, disp), full, file, gpu_free };
        let (tx, _) = self.worker.get_or_insert_with(spawn);
        if tx.send(job).is_ok() {
            self.loaded = true;
            if let Some(r) = self.run.as_mut() {
                r.busy = Some(frame);
                r.prompts = (0, 0);
                r.in_hd = false;
            }
            self.say(uid, fill(t("Analysing frame {}…"), &[&frame]), false);
        }
    }

    /// Whether the current frame's analysis of each node no longer fits its input (checked again
    /// when the frame or the analysis changes).
    fn check_stale(&mut self, e: &mut Engine) {
        let frame = e.graph.frame;
        let nodes: Vec<(usize, u64, u64)> = e
            .graph
            .ids()
            .filter_map(|i| {
                let n = e.graph.get(i)?;
                let NodeKind::AiCryptomatte(ap) = &n.kind else { return None };
                Some((i, n.uid, ap.rev))
            })
            .collect();
        for (id, uid, rev) in nodes {
            if self.stale.get(&uid).is_some_and(|(k, _)| *k == (frame, rev)) {
                continue;
            }
            let s = e.aicrypto_stale(id);
            self.stale.insert(uid, ((frame, rev), s));
            let objects = e
                .crypto_manifests(id)
                .into_iter()
                .find(|m| m.layer == AICRYPTO_LAYER)
                .map(|m| adam_matte::subjects::top_level(&m.entries))
                .unwrap_or_default();
            self.objects.insert(uid, ((frame, rev), objects));
        }
    }
}

/// The node's panel. The model: the installed versions, or a folder chosen by its path.
pub fn panel(ui: &mut egui::Ui, uid: u64, ap: &mut AiCryptoParams, st: &mut AiCryptoUi, frame: i32) -> Option<AiCryptoCmd> {
    let mut cmd = None;
    // no add-on to run the model: one line in place of the model's controls (the model, the next
    // analysis' settings, the Analyse buttons); what was analysed stays and can still be picked
    let missing = crate::addons_ai::crypto_missing();
    if let Some(line) = missing {
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(crate::theme::warn(), line);
            crate::addons_ui::manage_button(ui);
        });
    } else {
        let models = st.models().to_vec();
        ui.horizontal(|ui| {
            ui.label(t("model"));
            let newest = models.last().map(|(n, _)| n.clone()).unwrap_or_default();
            let shown = if ap.model.is_empty() { fill(t("newest ({})"), &[&newest]) } else { ap.model.clone() };
            egui::ComboBox::from_id_salt(("aicrypto_model", uid)).selected_text(shown).icon(crate::combo::chevron).show_ui(ui, |ui| {
                ui.selectable_value(&mut ap.model, String::new(), fill(t("newest ({})"), &[&newest]));
                for (n, _) in &models {
                    ui.selectable_value(&mut ap.model, n.clone(), n);
                }
            });
            if ui.button(t("Browse…")).on_hover_text(t("Choose a model folder by its path.")).clicked() {
                if let Some(d) = rfd::FileDialog::new().set_title(t("Auto Cryptomatte model folder")).pick_folder() {
                    ap.model = d.to_string_lossy().replace('\\', "/");
                }
            }
        })
        .response
        .on_hover_text(t("Models are folders under models/aicrypto beside the program or in the data folder; a new version appears here once copied. A folder anywhere else can be chosen by its path."));
        if models.is_empty() && !adam_engine::paths::is_absolute(&ap.model) {
            // the model Gear publishes, with its HD edges: once downloaded, the list is read again
            match crate::model_files::set(crate::model_files::Kind::Crypto, crate::model_files::CRYPTO_MODEL).filter(|s| crate::model_files::runs_here(s)) {
                Some(set) => {
                    if crate::model_files::row(ui, set, t("No Auto Cryptomatte model installed.")) == crate::model_files::State::Ready {
                        st.models = None;
                    }
                }
                None => {
                    ui.colored_label(crate::theme::error(), t("No Auto Cryptomatte model installed."));
                }
            }
        }
        knob(ui, &mut ap.threshold, 0.05..=0.95, &t("threshold"), 0.5).on_hover_text(t("Lowest score a detection needs: lower finds more (and more mistakes). For the next analysis."));
        ui.checkbox(&mut ap.english, t("English names (/tree_1/leaves)")).on_hover_text(t("Otherwise French names (/arbre_1/feuilles). For the next analysis."));
        ui.checkbox(&mut ap.hd, t("HD edges")).on_hover_text(t("Each object cut again at the plate's own size, its edges matted: they follow the picture to the pixel instead of the model's coarse masks. Slower (a minute or so on a 4K frame). For the next analysis."));
    }
    ui.separator();
    let mine = st.run.as_ref().filter(|r| r.uid == uid);
    let other = st.run.is_some() && mine.is_none();
    if missing.is_none() {
        ui.horizontal(|ui| {
            let idle = st.run.is_none();
            let busy_tip = t("Another Auto Cryptomatte node is being analysed: one analysis at a time.");
            let b = ui.add_enabled(idle, egui::Button::new(t("Analyse this frame")));
            let b = if other { b.on_disabled_hover_text(busy_tip) } else { b };
            if b.clicked() {
                cmd = Some(AiCryptoCmd::Frame);
            }
            let b = ui.add_enabled(idle, egui::Button::new(t("Analyse the shot"))).on_hover_text(t("Every frame of the timeline's in / out range. Names are given per frame: on a shot, pick by class (/tree_*) rather than by number."));
            let b = if other { b.on_disabled_hover_text(busy_tip) } else { b };
            if b.clicked() {
                cmd = Some(AiCryptoCmd::Shot);
            }
            if mine.is_some() && ui.button(t("Stop")).clicked() {
                cmd = Some(AiCryptoCmd::Stop);
            }
        });
    }
    if let Some(r) = mine {
        let overall = (r.done as f32 + r.part()) / r.total.max(1) as f32;
        ui.add(egui::ProgressBar::new(overall).text(fill(t("frame {} of {}"), &[&(r.done + 1).min(r.total), &r.total])));
    }
    if let Some((text, error)) = st.status.get(&uid) {
        let col = if *error { egui::Color32::from_rgb(240, 110, 90) } else { ui.visuals().weak_text_color() };
        ui.colored_label(col, text);
    }
    if st.stale.get(&uid).is_some_and(|(_, s)| *s) {
        ui.colored_label(crate::theme::warn(), t("The input's size changed since this frame was analysed: analyse it again (its layers are black meanwhile)."));
    }
    match ap.frames.len() {
        0 => {
            ui.label(t("Nothing analysed yet: the Cryptomatte layers are black."));
        }
        1 => {
            let f = ap.frames.first().copied().unwrap_or(frame);
            ui.checkbox(&mut ap.still, fill(t("A still: frame {} stands for every frame"), &[&f])).on_hover_text(t("Off: the frames not analysed are black (a shot analysed one frame at a time)."));
        }
        n => {
            let shown = if ap.frames.contains(&frame) { t("this frame: analysed") } else { t("this frame: not analysed (black)") };
            ui.label(format!("{} · {shown}", fill(t("{} frames analysed"), &[&n])));
        }
    }
    subjects_panel(ui, uid, ap, st, &mut cmd);
    ui.separator();
    if ui.button(t("Add a Cryptomatte to pick the objects")).on_hover_text(t("A Cryptomatte node on the layer crypto_ai: pick with the picker, by name or with jokers (/tree_1/*).")).clicked() {
        cmd = Some(AiCryptoCmd::AddPicker);
    }
    cmd
}

/// The high-quality subjects: the objects of the frame to tick, the button drawing
/// their edges, its progress.
fn subjects_panel(ui: &mut egui::Ui, uid: u64, ap: &mut AiCryptoParams, st: &AiCryptoUi, cmd: &mut Option<AiCryptoCmd>) {
    let objects = st.objects.get(&uid).map(|(_, o)| o.clone()).unwrap_or_default();
    if objects.is_empty() && ap.subjects.is_empty() {
        return;
    }
    ui.separator();
    let tip = t("The ticked objects' edges drawn again (long hair, strands in the wind, a light shoulder against a light wall), guided by the analysis; the other objects share the rest.");
    ui.label(t("High-quality subjects")).on_hover_text(tip);
    ui.horizontal(|ui| {
        ui.label(t("edges"));
        let here = t("this computer (BiRefNet)");
        let addon = t("add-on");
        egui::ComboBox::from_id_salt(("aicrypto_edges", uid))
            .selected_text(if ap.server_edges { addon } else { here })
            .icon(crate::combo::chevron)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut ap.server_edges, false, here).on_hover_text(t(
                    "A matting model on this computer's processor: half a minute per subject, sharp edges on solid objects, strands kept.",
                ));
                ui.selectable_value(&mut ap.server_edges, true, addon)
                    .on_hover_text(t("An add-on's task, run where its panel says: minutes per subject; the finest strands, softer edges where it hesitates."));
            });
    });
    if !ap.server_edges {
        if let Some(set) = crate::model_files::set(crate::model_files::Kind::Edges, "") {
            crate::model_files::row(ui, set, t("Edge model not installed: the subjects cannot be drawn on this computer yet."));
        }
    }
    ui.horizontal_wrapped(|ui| {
        // the ticked ones not on this frame stay listed, to untick them
        let mut all = objects.clone();
        all.extend(ap.subjects.iter().filter(|s| !objects.contains(s)).cloned());
        for name in all {
            let mut on = ap.subjects.contains(&name);
            if ui.checkbox(&mut on, &name).changed() {
                if on {
                    ap.subjects.push(name.clone());
                } else {
                    ap.subjects.retain(|s| s != &name);
                }
            }
        }
    });
    let mine = st.hq.as_ref().is_some_and(|h| h.uid == uid) || st.merge.as_ref().is_some_and(|m| m.uid == uid);
    ui.horizontal(|ui| {
        let label = if ap.subjects.is_empty() { t("Back to the analysis") } else { t("Refine the subjects") };
        let b = ui.add_enabled(!st.busy() && !ap.frames.is_empty(), egui::Button::new(label));
        let b = if ap.subjects.is_empty() {
            b.on_hover_text(t("No subject ticked: the analysed frames go back to the model's own edges."))
        } else {
            b.on_hover_text(t("On every analysed frame (within the in / out marks if set). A subject already drawn on a frame is reused; analysing the frame again drops it."))
        };
        if b.clicked() {
            *cmd = Some(AiCryptoCmd::Refine);
        }
        if mine && ui.button(t("Stop")).clicked() {
            *cmd = Some(AiCryptoCmd::StopRefine);
        }
    });
    if let Some(h) = st.hq.as_ref().filter(|h| h.uid == uid) {
        let s = h.run.snapshot();
        let (k, n) = s.subject;
        ui.weak(fill(t("subject {} of {} ({})"), &[&k.max(1), &n, &s.name]));
        if let Some(m) = &s.mask {
            crate::edge_task::bar(ui, m);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::needs_more_room;

    #[test]
    fn more_room_only_on_a_new_measure_of_a_full_card() {
        let gb = 1u64 << 30;
        let total = 24 * gb;
        // 2 GB free of 24: under 10 %, a new measure: one more buffer
        assert!(needs_more_room(Some(2 * gb), total, None));
        assert!(needs_more_room(Some(2 * gb), total, Some(3 * gb)));
        // the same measure acted on already: wait for the next one
        assert!(!needs_more_room(Some(2 * gb), total, Some(2 * gb)));
        // room enough, or the card not measured
        assert!(!needs_more_room(Some(5 * gb), total, None));
        assert!(!needs_more_room(None, total, None));
        assert!(!needs_more_room(Some(0), 0, None));
    }
}
