//! Add-on Task node: runs a task of an add-on over a clip, and serves the frames that come back
//! like a Read would.
//!
//! - The add-on's program declares the task: its inputs, its settings, where it can run
//!   (`task::TaskParams` keeps what it said, so a scene opens and shows its results without it).
//!   `gear.comfyui` runs ComfyUI graphs this way; the node knows nothing of servers or models.
//! - A result is keyed by the task, its settings, the range and the clips that went in
//!   (`TaskParams::key`). `Engine::workflow_refresh` (every frame) tells the graph which nodes have
//!   their result on disk (`Graph::workflow_ready`): those are evaluated as a Read of the frame's
//!   EXR; the others pass their first input through.
//! - `runs`: what the engine, the tools, the farm and the window ask of a run; `job`: a run in its
//!   own thread; `task_run`: what it does; `encode`: colour and files; `cache`: the results on disk.
//! - The run exports its input frames through the engine's thread: the job thread asks for one
//!   frame at a time (`job::ExportRequest`) and `Engine::workflow_service`, called by the window
//!   at every repaint (or in a loop by the farm, `workflow_wait`), renders it exactly, like a
//!   Write, and answers. The graphics card is only ever used from the engine's thread.

pub mod cache;
pub mod encode;
mod job;
pub mod runs;
mod status;
pub mod task;
pub mod task_run;

pub use status::{State, WorkflowStatus};
pub use task::TaskParams;

use crate::{anim, hash_ser, is_timeline_read, Engine, Graph, Node, NodeKind, Source};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Frames the node runs over.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Range {
    /// The scene's in / out points, else the input's frames.
    Auto,
    Custom {
        first: i32,
        last: i32,
    },
}

impl Default for Range {
    fn default() -> Self {
        Range::Auto
    }
}

impl Range {
    fn is_auto(&self) -> bool {
        matches!(self, Range::Auto)
    }
}

/// What the node is called until its task is chosen: then it goes by the task's name.
pub const NO_TASK: &str = "Add-on Task";

/// Add-on Task node settings.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct WorkflowParams {
    #[serde(skip_serializing_if = "Range::is_auto")]
    pub range: Range,
    /// The task the node runs. None: not chosen yet, the input passes through.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task: Option<Box<TaskParams>>,
}

impl WorkflowParams {
    pub fn input_names(&self) -> &'static [&'static str] {
        self.task.as_ref().map_or(&["A"], |t| t.input_names())
    }

    /// The task's name: the one its add-on gave it, else its id. None when none is chosen.
    pub fn task_name(&self) -> Option<&str> {
        let task = self.task.as_ref()?;
        Some(task.spec().map_or(&task.task, |s| &s.name))
    }
}

/// What the add-ons offer a node, for the tools. Their programs are started for this: one that has
/// not answered yet says so.
fn offered() -> Vec<Value> {
    use crate::addon_programs::{jobs_of, programs};
    let of = |p: &crate::addon_programs::AddonProgram| {
        let tasks = jobs_of(&p.addon).and_then(|j| j.listing()).map(|l| {
            let row = |t: &gear_addon_live::job::Task| json!({"task": t.id, "name": t.name, "variant": t.variant, "description": t.description});
            l.tasks.iter().filter(|t| task::fits_a_node(t)).map(row).collect::<Vec<_>>()
        });
        let state = tasks.is_none().then(|| no_answer(&p.addon));
        json!({"addon": p.addon, "name": p.name, "tasks": tasks, "state": state})
    };
    programs().iter().filter(|p| p.has_jobs).map(of).collect()
}

/// Why an add-on has not said what it can do.
fn no_answer(addon: &str) -> String {
    match crate::addon_programs::session_of(addon).map(|s| s.phase()) {
        Some(gear_addon_live::host::Phase::Failed(why)) => why,
        _ => "starting: ask again in a moment".into(),
    }
}

/// The task a tool gives a node (`node`: the node's new value), completed with what its add-on
/// says of it: the node's inputs and settings come from there. Without a window (`wait`) the
/// add-on's answer is waited for. A window is not held up: the tool is told to ask again.
pub(crate) fn describe_task(node: &mut Value, wait: bool) -> Result<(), String> {
    let Some(slot) = node.pointer_mut("/kind/Workflow/task").filter(|t| !t.is_null()) else { return Ok(()) };
    let mut task: TaskParams = serde_json::from_value(slot.clone()).map_err(|e| e.to_string())?;
    let addon = &task.addon;
    let jobs = crate::addon_programs::jobs_of(addon).ok_or_else(|| format!("the add-on {addon} is not installed, or is switched off"))?;
    let listing = if wait { jobs.wait_listing().ok() } else { jobs.listing() };
    let listing = listing.ok_or_else(|| format!("the add-on {addon} has not answered yet ({})", no_answer(addon)))?;
    task.sync(&listing)?;
    *slot = json!(task);
    Ok(())
}

/// A number that looks drawn at random: for the names of runs, and seeds.
fn fnv(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// A seed for the dice of a seed setting: below 2^24, easy to read and to type again.
pub fn random_seed() -> i64 {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    (fnv(&format!("{t}{:?}", std::thread::current().id())) % (1 << 24)) as i64
}

/// The node in step with what its add-on says now of its task. The scene has what the task was:
/// a program is not started for this (a scene opened, a farm that finds the result in the cache),
/// only one that runs already is followed.
pub fn sync_node(n: &mut Node) {
    let NodeKind::Workflow(wp) = &n.kind else { return };
    let Some(t) = &wp.task else { return };
    let running = crate::addon_programs::session_of(&t.addon).is_some_and(|s| s.process().is_some());
    let listing = crate::addon_programs::jobs_of(&t.addon).filter(|_| running).and_then(|j| j.listing());
    if let Some(l) = listing {
        sync_task(n, &l);
    }
}

/// Follow a listing already received by the panel, keeping wires by port id. Whether it followed:
/// the node stays as it is when a wire would be cut, the installed add-on lacking an input that is
/// connected here (an older version of it).
pub fn sync_task(n: &mut Node, listing: &gear_addon_live::job::Listing) -> bool {
    let mut new = n.clone();
    let NodeKind::Workflow(wp) = &mut new.kind else { return true };
    let Some(task) = &mut wp.task else { return true };
    let old_names = task.input_names();
    if task.sync(listing).is_err() {
        return true;
    }
    sync_inputs(&mut new, old_names);
    let wires = |n: &Node| n.inputs.iter().flatten().count();
    let follows = wires(&new) >= wires(n);
    if follows {
        *n = new;
    }
    follows
}

/// After the user chose a task: the wires follow from the inputs the node had (`from`), then the
/// node follows its add-on.
pub fn task_chosen(n: &mut Node, from: &[&str]) {
    sync_inputs(n, from);
    sync_node(n);
}

/// The wires stay with the inputs of the same name. The picture at the first input also stays when
/// both names of that input are gone (`A` of an empty node, `clip` of a task).
fn sync_inputs(n: &mut Node, old_names: &[&str]) {
    let new_names = n.kind.input_names();
    if old_names != new_names || n.inputs.len() != new_names.len() {
        let old: Vec<Option<usize>> = n.inputs.clone();
        let wire = |k: usize| old.get(k).copied().flatten();
        n.inputs = new_names.iter().map(|name| old_names.iter().position(|o| o == name).and_then(wire)).collect();
        if let ([was, ..], [is, ..]) = (old_names, new_names) {
            if !old_names.contains(is) && !new_names.contains(was) {
                n.inputs[0] = wire(0);
            }
        }
    }
}

/// The enabled Workflow nodes the image of `root` comes from (`root` included), each one after
/// the nodes that feed it: the order their runs must take (a Workflow fed by another needs its
/// result). Only what the render computes: not the inputs a Switch leaves out, nor what a disabled
/// node ignores. A run sends pictures away and may be paid for.
pub fn workflow_nodes_upstream(g: &Graph, root: usize) -> Vec<usize> {
    upstream_first(&[root], |n| g.active_inputs(n)).into_iter().filter(|&n| is_workflow(g, n) && g.get(n).is_some_and(|n| !n.disabled)).collect()
}

fn is_workflow(g: &Graph, n: usize) -> bool {
    matches!(g.get(n).map(|n| &n.kind), Some(NodeKind::Workflow(_)))
}

/// `roots` and what is upstream of them, each node once and after those that feed it.
fn upstream_first(roots: &[usize], inputs: impl Fn(usize) -> Vec<usize>) -> Vec<usize> {
    let (mut seen, mut order) = (HashSet::new(), Vec::new());
    // (node, its inputs are done)
    let mut stack: Vec<(usize, bool)> = roots.iter().rev().map(|&n| (n, false)).collect();
    while let Some((n, done)) = stack.pop() {
        if done {
            order.push(n);
        } else if seen.insert(n) {
            stack.push((n, true));
            stack.extend(inputs(n).into_iter().rev().map(|i| (i, false)));
        }
    }
    order
}

/// How serious a node issue is (graph badge, panel line).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    Info,
    Warning,
    Error,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Issue {
    pub severity: Severity,
    pub text: String,
}

/// What the engine knows of a Workflow node's result (set every frame, `Graph::workflow_ready`).
#[derive(Clone, Debug)]
pub struct Served {
    pub key: String,
    pub first: i32,
    pub last: i32,
    /// The result is on disk: its description.
    pub info: Option<Arc<cache::JobInfo>>,
}

impl Served {
    /// The frame of the result shown at timeline frame `f` (held at the ends).
    pub fn index_at(&self, f: i32) -> usize {
        // (an add-on's result may cover other frames than its input)
        let (first, last) = self.info.as_ref().map_or((self.first, self.last), |i| (i.first, i.last));
        (f.clamp(first, last) - first) as usize
    }
}

/// A node's result key kept between frames (`Engine::workflow_key`): what it was made from,
/// when, and the key with its range.
pub struct KeyMemo {
    pub sig: u64,
    pub at: Instant,
    pub key: String,
    pub first: i32,
    pub last: i32,
}

/// How long a kept key is trusted when nothing moved (the plate files are stamped again after).
const KEY_RECHECK: Duration = Duration::from_secs(1);

// ----------------------------------------------------------------------------- the key --

/// Modification time and size of a file, or "missing", as read now.
fn stat_stamp(path: &str) -> String {
    match std::fs::metadata(path) {
        Ok(m) => {
            format!("{}:{}", m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0), m.len())
        }
        Err(_) => "missing".into(),
    }
}

/// Modification time and size of a file, or "missing": the files of a sequence are part of a
/// clip's fingerprint (a plate rendered again under the same names is another clip). Looked at
/// once a second at most (the keys are recomputed at every repaint).
fn file_stamp(path: &str) -> String {
    stamp_memo(path, STAMP_TTL, || stat_stamp(path))
}

/// Every file of a sequence over frames `a..=b`, as one stamp: a frame rendered again anywhere
/// in the range makes another clip, and a frame missing is told apart from one there. A long
/// range on a network share is many files, so this is looked at every few seconds at most.
fn range_stamp(pattern: &str, a: i32, b: i32) -> String {
    stamp_memo(&format!("range:{pattern}:{a}:{b}"), RANGE_STAMP_TTL, || {
        let mut h = blake3::Hasher::new();
        for f in a..=b {
            h.update(stat_stamp(&crate::seq::frame_path(pattern, f)).as_bytes());
            h.update(b"\n");
        }
        h.finalize().to_hex()[..16].to_string()
    })
}

/// The first and last frame of a sequence on disk, as a stamp (a time node upstream may reach
/// any frame of it). Once a second at most.
fn sequence_stamp(pattern: &str) -> String {
    stamp_memo(&format!("seq:{pattern}"), STAMP_TTL, || match crate::seq::scan(pattern) {
        Some((a, b)) => format!("{a}-{b} {} {}", file_stamp(&crate::seq::frame_path(pattern, a)), file_stamp(&crate::seq::frame_path(pattern, b))),
        None => "missing".into(),
    })
}

/// How long a file stamp is believed, and how long a whole range's stamp is.
const STAMP_TTL: Duration = Duration::from_secs(1);
const RANGE_STAMP_TTL: Duration = Duration::from_secs(5);

fn stamp_memo(key: &str, ttl: Duration, compute: impl FnOnce() -> String) -> String {
    static MEMO: OnceLock<Mutex<HashMap<String, (String, Instant)>>> = OnceLock::new();
    let memo = MEMO.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let mut m = memo.lock().unwrap_or_else(|p| p.into_inner());
        if EXPIRE_STAMPS.swap(false, std::sync::atomic::Ordering::Relaxed) {
            m.clear();
        }
        if let Some((v, at)) = m.get(key) {
            if at.elapsed() < ttl {
                return v.clone();
            }
        }
    }
    // computed outside the lock: a sequence's stamp is made of its files' stamps
    let v = compute();
    memo.lock().unwrap_or_else(|p| p.into_inner()).insert(key.to_string(), (v.clone(), Instant::now()));
    v
}

/// Drops the remembered file stamps (tests, a plate just written).
pub fn forget_stamps() {
    EXPIRE_STAMPS.store(true, std::sync::atomic::Ordering::Relaxed);
}

static EXPIRE_STAMPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Nodes that show their input at another frame than the timeline's: a Read behind one may be
/// read at any of its frames, so its whole sequence counts, not the range alone.
fn shifts_time(kind: &NodeKind) -> bool {
    matches!(kind, NodeKind::TimeOffset { .. } | NodeKind::FrameHold(_) | NodeKind::FrameRange(_) | NodeKind::Retime(_) | NodeKind::TemporalSmooth(_))
}

/// Fingerprint of the clip a node delivers over `range`: everything upstream of `root` except
/// what only says which frame is shown (the values the curves give at the frame), the files of
/// the sequences and clips over the range (their first and last frame's stamps; `resolve` turns a
/// Read's path into the file's) and the stills. Two scenes feeding the same frames give the same
/// fingerprint.
pub fn clip_hash(g: &Graph, root: usize, sources: &[Arc<Source>], range: Option<(i32, i32)>, resolve: &dyn Fn(&str) -> String) -> [u8; 32] {
    let mut order: Vec<usize> = Vec::new();
    let mut seen = HashSet::new();
    fn visit(g: &Graph, n: usize, seen: &mut HashSet<usize>, out: &mut Vec<usize>) {
        if !seen.insert(n) {
            return;
        }
        if let Some(nd) = g.get(n) {
            for i in nd.inputs.iter().flatten() {
                visit(g, *i, seen, out);
            }
        }
        out.push(n);
    }
    visit(g, root, &mut seen, &mut order);
    let pos: HashMap<usize, u32> = order.iter().enumerate().map(|(k, &id)| (id, k as u32)).collect();
    // a time node anywhere upstream: the Reads behind it may be read at any frame
    let shifted = order.iter().any(|&id| g.get(id).is_some_and(|n| shifts_time(&n.kind) && !n.disabled));
    let mut h = blake3::Hasher::new();
    for &id in &order {
        let Some(n) = g.get(id) else { continue };
        h.update(b"node");
        match &n.kind {
            // a sequence Read: its files, not the one shown now
            NodeKind::Read { source, path, on_missing, first, last, before, after, frame_offset, psd_layers, raw, exr_space } => {
                h.update(b"read");
                h.update(path.as_bytes());
                hash_ser::feed(&mut h, &(on_missing, first, last, before, after, frame_offset));
                if !psd_layers.is_empty() {
                    hash_ser::feed(&mut h, psd_layers);
                }
                // a RAW the Read develops: its development is part of the image sent
                if let Some(rp) = raw {
                    hash_ser::feed(&mut h, rp);
                }
                // the colour space it takes its EXR in, too
                if !exr_space.is_empty() {
                    h.update(b"exr_space");
                    h.update(exr_space.as_bytes());
                }
                if !is_timeline_read(path) {
                    if let Some(s) = sources.get(*source) {
                        h.update(s.name.as_bytes());
                        h.update(s.file_stamp().as_bytes());
                    }
                } else if let Some((a, b)) = range {
                    // the frames of the range: the clip itself, or every file of the range; the
                    // whole sequence when a time node sits between the Read and the node
                    let p = resolve(path);
                    if crate::is_video_path(&p) {
                        h.update(file_stamp(&p).as_bytes());
                    } else if shifted {
                        h.update(sequence_stamp(&p).as_bytes());
                    } else {
                        h.update(range_stamp(&p, a.saturating_sub(*frame_offset), b.saturating_sub(*frame_offset)).as_bytes());
                    }
                }
            }
            // a Workflow upstream: its own result (its key, and the run that made it: another run
            // of the same settings gives other frames), or what it passes through
            NodeKind::Workflow(_) => {
                h.update(b"workflow");
                match g.workflow_ready.get(&id) {
                    Some(Served { key, info: Some(info), .. }) => h.update(key.as_bytes()).update(info.job_id.as_bytes()),
                    _ => h.update(b"passthrough"),
                };
            }
            // a Measure passes its image through: its settings and the values it measured
            // change no result (as in `hash_of`)
            NodeKind::Measure(_) => {
                h.update(b"Measure");
            }
            kind => {
                if n.anim.is_empty() {
                    hash_ser::feed(&mut h, kind);
                    h.update(bytemuck::bytes_of(&n.params));
                } else {
                    // animated: the settings at their first key (the curves say the rest)
                    let mut v = anim::node_value(n);
                    for (path, c) in &n.anim {
                        if let Some(x) = c.keys.first().map(|k| k.value).or(c.base.filter(|_| c.has_expr())) {
                            anim::set_path(&mut v, path, x);
                        }
                    }
                    hash_ser::feed(&mut h, &v);
                }
            }
        }
        if !n.anim.is_empty() && !matches!(n.kind, NodeKind::Measure(_)) {
            hash_ser::feed(&mut h, &n.anim);
        }
        h.update(&[n.disabled as u8]);
        if !n.mask_ch.is_default() {
            h.update(n.mask_ch.layer.as_bytes());
            h.update(&[n.mask_ch.channel]);
        }
        for inp in &n.inputs {
            match inp.and_then(|j| pos.get(&j)) {
                Some(p) => h.update(&p.to_le_bytes()),
                None => h.update(&u32::MAX.to_le_bytes()),
            };
        }
    }
    *h.finalize().as_bytes()
}

// -------------------------------------------------------------------------- the engine --

/// May a farm render make a Workflow result? Only into a cache on shared storage, named by
/// `GEAR_COMP_CACHE` (`var`): every render node then sees the one result, the first chunk makes it
/// and the others wait for it (the result key's lock). On the local default cache each chunk
/// would run the whole job, each with its own seed, and render what nobody looked at.
pub fn farm_cache_check(var: Option<&str>) -> Result<(), String> {
    match var.map(str::trim).filter(|v| !v.is_empty()) {
        Some(_) => Ok(()),
        None => Err(format!(
            "its result is not in the cache, and this render node's cache is local ({}): a farm needs the result where every node sees it. Run the node in Gear Comp with the cache on shared storage (GEAR_COMP_CACHE in the settings), or set GEAR_COMP_CACHE on the render nodes to that folder so that the first chunk makes it and the others wait for it",
            adam_core::platform::cache_dir().display()
        )),
    }
}

impl Engine {
    /// The range a Workflow node runs over: its own, the scene's in / out, else its input's
    /// frames, else frame 1 (a still).
    pub fn workflow_range(&mut self, id: usize) -> Option<(i32, i32)> {
        let wp = match self.graph.get(id).map(|n| &n.kind) {
            Some(NodeKind::Workflow(wp)) => wp.clone(),
            _ => return None,
        };
        match wp.range {
            Range::Custom { first, last } => Some((first.min(last), first.max(last))),
            // a still input (no sequence or clip upstream): one frame, frame 1 as a Write renders
            // a still, so the key does not follow the playhead
            Range::Auto => self.graph.in_out.or_else(|| self.frame_range_of(id)).or(Some((1, 1))),
        }
    }

    /// The result key of a Workflow node and its range: None without a task, or with an input it
    /// needs not connected. Asked every frame, so the key is kept per node and made again only
    /// when what it depends on moved: the node's and its inputs' hashes (settings and wiring
    /// upstream), the scene's in / out; and once a second regardless, for a plate re-rendered on
    /// disk (`clip_hash` stamps its files).
    pub fn workflow_key(&mut self, id: usize) -> Option<(String, i32, i32)> {
        let (uid, sig) = {
            let node = self.graph.get(id)?;
            let mut h = blake3::Hasher::new();
            h.update(&node.hash.to_le_bytes());
            for i in node.inputs.iter().flatten() {
                h.update(&self.graph.get(*i).map(|n| n.hash).unwrap_or(0).to_le_bytes());
            }
            let (a, b) = self.graph.in_out.unwrap_or((i32::MIN, i32::MIN));
            h.update(&a.to_le_bytes());
            h.update(&b.to_le_bytes());
            let sig = u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap_or([0; 8]));
            (node.uid, sig)
        };
        if let Some(m) = self.workflow_keys.get(&uid) {
            if m.sig == sig && m.at.elapsed() < KEY_RECHECK {
                return Some((m.key.clone(), m.first, m.last));
            }
        }
        let r = self.workflow_key_now(id);
        match &r {
            Some((key, first, last)) => {
                self.workflow_keys.insert(uid, KeyMemo { sig, at: Instant::now(), key: key.clone(), first: *first, last: *last });
            }
            None => {
                self.workflow_keys.remove(&uid);
            }
        }
        r
    }

    /// `workflow_key` made now, whatever is kept (a run or a forget, right after a change).
    pub fn workflow_key_now(&mut self, id: usize) -> Option<(String, i32, i32)> {
        let t = self.task_of(id)?;
        let (first, last) = self.workflow_range(id)?;
        let key = t.key(first, last, &self.task_feeds(id, &t, first, last)).ok()?;
        Some((key, first, last))
    }

    /// What Workflow node `id` asks of an add-on.
    fn task_of(&self, id: usize) -> Option<TaskParams> {
        match self.graph.get(id).map(|n| &n.kind) {
            Some(NodeKind::Workflow(wp)) => wp.task.as_deref().cloned(),
            _ => None,
        }
    }

    /// What is connected to the task's inputs, known by the digests of the clips: no frame is
    /// rendered to know a result's key.
    fn task_feeds(&self, id: usize, t: &TaskParams, first: i32, last: i32) -> Vec<task::Feed> {
        let Some(node) = self.graph.get(id) else { return Vec::new() };
        let digest = |src| clip_hash(&self.graph, src, &self.sources, Some((first, last)), &|p| self.resolve_path(p));
        t.pictures()
            .enumerate()
            .filter_map(|(slot, port)| Some((port, node.inputs.get(slot).copied().flatten()?)))
            .map(|(port, src)| task::Feed {
                port: port.id.clone(),
                fingerprint: digest(src).iter().map(|b| format!("{b:02x}")).collect(),
                rate: self.graph.fps_or_default() as f64,
                pixel_aspect: 1.0,
            })
            .collect()
    }

    /// The connected inputs of Workflow node `id` as its task names them: (name, node id); None
    /// without a task, or an input it wants not connected.
    fn workflow_sources(&self, id: usize) -> Option<Vec<(String, usize)>> {
        let (node, t) = (self.graph.get(id)?, self.task_of(id)?);
        let mut v = Vec::new();
        for (slot, port) in t.pictures().enumerate() {
            match node.inputs.get(slot).copied().flatten() {
                Some(src) => v.push((port.id.clone(), src)),
                None if port.optional => {}
                None => return None,
            }
        }
        Some(v)
    }

    /// The clips feeding Workflow node `id` over `first..=last`, as one digest: what a run's
    /// frames are made of. Taken when a run starts and compared at every frame it exports
    /// (`workflow_service`): a node edited upstream, a plate rendered again or the range moved
    /// makes another digest, and the run stops rather than keep frames of two states under one
    /// key.
    pub fn workflow_inputs_digest(&self, id: usize, first: i32, last: i32) -> Option<[u8; 32]> {
        let sources_of = self.workflow_sources(id)?;
        let mut h = blake3::Hasher::new();
        for (name, src) in sources_of {
            h.update(name.as_bytes());
            h.update(&clip_hash(&self.graph, src, &self.sources, Some((first, last)), &|p| self.resolve_path(p)));
        }
        Some(*h.finalize().as_bytes())
    }

    /// Tells the graph which Workflow nodes have their result on disk (every frame, before the
    /// rehash): `Graph::workflow_ready`.
    pub fn workflow_refresh(&mut self) {
        let mut ids: Vec<usize> = self.graph.ids().filter(|&i| is_workflow(&self.graph, i)).collect();
        if ids.is_empty() && self.graph.workflow_ready.is_empty() {
            return;
        }
        // a Workflow after those that feed it: its key says which results they serve
        if ids.len() > 1 {
            ids = upstream_first(&ids, |n| self.graph.get(n).map_or(Vec::new(), |n| n.inputs.iter().flatten().copied().collect()));
            ids.retain(|&i| is_workflow(&self.graph, i));
        }
        let mut retire: Vec<String> = Vec::new();
        let mut moved = false;
        for &id in &ids {
            // one looked at before this one serves something else than the nodes' hashes say: the
            // key kept for them is not this one's any more
            if moved {
                if let Some(uid) = self.graph.get(id).map(|n| n.uid) {
                    self.workflow_keys.remove(&uid);
                }
            }
            let mut served = None;
            if let Some((key, first, last)) = self.workflow_key(id) {
                let info = cache::ready(&key);
                // the same key served by another run than before (a run of this Gear Comp, the farm,
                // another Gear Comp writing the cache, or the folder forgotten): its opened frames
                // are stale
                if let Some(prev) = self.graph.workflow_ready.get(&id) {
                    let prev_job = prev.info.as_ref().map(|i| i.job_id.as_str());
                    let new_job = info.as_ref().map(|i| i.job_id.as_str());
                    if prev.key == key && prev_job.is_some() && prev_job != new_job {
                        retire.push(key.clone());
                    }
                }
                served = Some(Served { key, first, last, info });
            }
            let what = |s: Option<&Served>| s.and_then(|s| Some((s.key.clone(), s.info.as_ref()?.job_id.clone())));
            moved |= what(served.as_ref()) != what(self.graph.workflow_ready.get(&id));
            match served {
                Some(s) => self.graph.workflow_ready.insert(id, s),
                None => self.graph.workflow_ready.remove(&id),
            };
        }
        self.graph.workflow_ready.retain(|id, _| ids.contains(id));
        for key in retire {
            self.workflow_retire_sources(&key);
        }
    }

    /// The EXR of the result frame shown at the current frame by a ready Workflow node, as a
    /// source index (opened on first use, kept like a sequence frame).
    pub(crate) fn workflow_served_source(&mut self, id: usize) -> Option<usize> {
        let s = self.graph.workflow_ready.get(&id)?;
        s.info.as_ref()?;
        let file = cache::frame_file(&cache::dir(&s.key), s.index_at(self.graph.frame));
        if !file.is_file() {
            // the result folder was removed or is incomplete: not ready, size and layers agree
            let key = s.key.clone();
            cache::refresh(&key);
            if let Some(s) = self.graph.workflow_ready.get_mut(&id) {
                s.info = None;
            }
            return None;
        }
        let i = self.source_for_path(&file).ok()?;
        self.sources[i].set_seq(true);
        Some(i)
    }

    /// Removes node `id`'s result from the cache: the node passes its input through again until
    /// the next run. Returns whether there was one.
    pub fn workflow_forget(&mut self, id: usize) -> Result<bool, String> {
        let (key, _, _) = self.workflow_key_now(id).ok_or("the node has no result key (no task chosen, or an input not connected)")?;
        let uid = self.graph.get(id).map(|n| n.uid);
        let removed = cache::forget(&key)?;
        if let Some(uid) = uid {
            self.workflow_done.remove(&(self.scene_session, uid));
        }
        self.workflow_refresh();
        self.graph.rehash(&self.sources);
        Ok(removed)
    }

    /// A Read of node `id`'s result (the cache's EXR frames), placed beside it, its frames at the
    /// node's range on the timeline. Returns the Read's id.
    pub fn workflow_read_back(&mut self, id: usize) -> Result<usize, String> {
        let s = self.graph.workflow_ready.get(&id).cloned().ok_or("the node has no result key (no task chosen, or an input not connected)")?;
        if s.info.is_none() {
            return Err("no result in the cache for these settings: run the node first".into());
        }
        let pattern = cache::frame_pattern(&cache::dir(&s.key));
        let keep_frame = self.graph.frame;
        let (src, keep) = self.read_file(std::path::Path::new(&pattern)).map_err(|e| e.to_string())?;
        // (read_file goes to the sequence's first frame)
        self.set_frame(keep_frame);
        let (name, pos) = self.graph.get(id).map(|n| (n.name.clone(), n.pos)).ok_or("no node with this id")?;
        let mut kind = NodeKind::read(src, keep);
        if let NodeKind::Read { frame_offset, path, .. } = &mut kind {
            // file frame 0 is the range's first frame
            *frame_offset = s.first;
            // a cache on shared storage (GEAR_COMP_CACHE): the Read names it through the variable, so
            // the same scene opens the frames on a render node whose path to that storage differs
            *path = cache::portable_path(path);
        }
        let rid = self.graph.add(&format!("{name}_result"), kind, vec![], [pos[0] + 240.0, pos[1]]);
        self.graph.rehash(&self.sources);
        Ok(rid)
    }

    /// Node `id`'s result copied out of the cache into `<scene folder>/task_results/<node>_<key>/`
    /// (its frames and `job.json`), and a Read of that copy placed beside the node, as Read back
    /// does. The Read names the folder relative to the scene, so the scene opens the frames
    /// offline, with the cache emptied, and after its folder moves. Another setting or seed is
    /// another key, so another folder: a collected variant is never overwritten. Files already
    /// there with the same size are left (collecting again is quick and changes nothing).
    /// Returns the Read's id and the folder.
    pub fn workflow_collect(&mut self, id: usize) -> Result<(usize, std::path::PathBuf), String> {
        let s = self.graph.workflow_ready.get(&id).cloned().ok_or("the node has no result key (no task chosen, or an input not connected)")?;
        if s.info.is_none() {
            return Err("no result in the cache for these settings: run the node first".into());
        }
        let scene_dir = self.scene_dir().ok_or("save the scene first: the result is copied into a folder beside it")?;
        let (name, pos) = self.graph.get(id).map(|n| (n.name.clone(), n.pos)).ok_or("no node with this id")?;
        let mut folder = format!("{}_{}", cache::file_name_part(&name), s.key.chars().take(12).collect::<String>());
        // the same settings run again (a seed left at -1 draws a new one at every run) keep their
        // key: the previous run collected there stays, this one goes into a folder of its own
        let job_id = cache::read_info(&cache::dir(&s.key))?.job_id;
        let there = scene_dir.join("task_results").join(&folder);
        if cache::read_info(&there).is_ok_and(|i| i.job_id != job_id) {
            folder = format!("{folder}_{}", cache::file_name_part(&job_id));
        }
        let dest = scene_dir.join("task_results").join(&folder);
        cache::copy_result(&cache::dir(&s.key), &dest)?;
        // the scene's own folder, written as the scene names a relative file
        let pattern = format!("./task_results/{folder}/f####.exr");
        let keep_frame = self.graph.frame;
        let (src, keep) = self.read_file(std::path::Path::new(&pattern)).map_err(|e| e.to_string())?;
        // (read_file goes to the sequence's first frame)
        self.set_frame(keep_frame);
        let mut kind = NodeKind::read(src, keep);
        if let NodeKind::Read { frame_offset, .. } = &mut kind {
            // file frame 0 is the range's first frame
            *frame_offset = s.first;
        }
        let rid = self.graph.add(&format!("{name}_result"), kind, vec![], [pos[0] + 240.0, pos[1]]);
        self.graph.rehash(&self.sources);
        Ok((rid, dest))
    }

    /// Retires the opened frames of result `key` (a run just replaced them on disk): the next
    /// evaluation opens the new files.
    pub(super) fn workflow_retire_sources(&mut self, key: &str) {
        let dir = crate::paths::key(&cache::dir(key).to_string_lossy().replace('\\', "/"));
        let stale: Vec<(usize, String)> = self
            .sources
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.is_missing() && crate::paths::key(&s.name).starts_with(&dir))
            .map(|(i, s)| (i, s.name.clone()))
            .collect();
        for (i, name) in stale {
            self.sources.replace(i, Source::missing(&name));
        }
    }

    /// What is wrong, or going on, with Workflow node `id` (graph badge, panel).
    pub fn workflow_issues(&self, id: usize) -> Vec<Issue> {
        let Some(n) = self.graph.get(id) else { return Vec::new() };
        let NodeKind::Workflow(wp) = &n.kind else { return Vec::new() };
        let name = wp.task_name().unwrap_or(NO_TASK);
        let issue = |severity, text: String| vec![Issue { severity, text: format!("{name}: {text}") }];
        let ready = self.graph.workflow_ready.get(&id).is_some_and(|s| s.info.is_some());
        let Some(t) = &wp.task else {
            return issue(Severity::Warning, "choose what it does in the node's panel".into());
        };
        if let Some(why) = t.problems().first() {
            return issue(Severity::Error, why.to_string());
        }
        if !ready && !crate::addon_programs::programs().iter().any(|p| p.addon == t.addon) {
            return issue(
                Severity::Warning,
                format!("the add-on {} is not installed, or is switched off: the node passes its input through", t.addon),
            );
        }
        let wired = |i: usize| n.inputs.get(i).copied().flatten().is_some();
        if let Some((_, p)) = t.pictures().enumerate().find(|(i, p)| !p.optional && !wired(*i)) {
            return issue(Severity::Warning, format!("input {} is not connected", p.name));
        }
        if let Some(s) = self.workflow_running(n.uid) {
            return issue(Severity::Info, format!("{} ({}%)", s.label, s.progress_percent()));
        }
        if ready {
            return Vec::new();
        }
        match self.workflow_done.get(&(self.scene_session, n.uid)).map(|s| s.state.clone()) {
            Some(State::Failed(e)) => issue(Severity::Error, e),
            Some(State::Cancelled) => issue(Severity::Warning, "run cancelled (Run in the node's panel)".into()),
            _ => issue(Severity::Warning, "not run yet (Run in the node's panel)".into()),
        }
    }

    /// The node for the tools (node_details): its task, settings with their paths, state, and the
    /// tasks it can be given.
    pub fn workflow_details(&self, id: usize) -> Value {
        let Some(n) = self.graph.get(id) else { return Value::Null };
        let NodeKind::Workflow(wp) = &n.kind else { return Value::Null };
        let issues: Vec<String> = self.workflow_issues(id).iter().map(|i| i.text.clone()).collect();
        let served = self.graph.workflow_ready.get(&id);
        let status = self.workflow_status(id).map(|s| {
            json!({
                "state": s.state.name(), "progress": (s.frac * 1000.0).round() / 1000.0, "label": s.label, "eta_s": s.eta_s,
                "error": match &s.state { State::Failed(e) => Some(e), _ => None },
            })
        });
        let mut details = match wp.task.as_deref() {
            Some(task) => Self::task_details(task),
            None => json!({
                "task": null,
                "offered": offered(),
                "paths": {"/kind/Workflow/task": "{\"addon\": …, \"task\": …}, one of \"offered\""},
            }),
        };
        details["range"] = match wp.range { Range::Auto => json!("auto"), Range::Custom { first, last } => json!([first, last]) };
        details["resolved_range"] = json!(served.map(|s| [s.first, s.last]));
        details["key"] = json!(served.map(|s| s.key.clone()));
        details["ready"] = json!(served.is_some_and(|s| s.info.is_some()));
        details["cache_dir"] = json!(served.filter(|s| s.info.is_some()).map(|s| cache::dir(&s.key).display().to_string()));
        details["status"] = status.unwrap_or(Value::Null);
        details["issues"] = json!(issues);
        details["tools"] = json!(
            "run_workflow {id} starts the run (the result then replaces the passed-through input); workflow_status {id?} follows it; \
             collect_workflow_result {id} copies the result beside the saved scene and reads it from there"
        );
        details
    }

    fn task_details(task: &TaskParams) -> Value {
        let spec = task.spec();
        let params: Vec<_> = spec
            .into_iter()
            .flat_map(|t| &t.settings)
            .map(|s| {
                let value = task.settings.get(&s.id);
                json!({
                    "name": s.id, "label": s.name, "type": s.kind, "path": format!("/kind/Workflow/task/settings/{}", s.id),
                    "value": value.unwrap_or(&s.default), "default": s.default, "min": s.min, "max": s.max,
                    "choices": s.options, "help": s.hint, "extra": s.extra, "hidden": s.extra && value.is_none(),
                })
            })
            .collect();
        json!({
            "addon": task.addon, "task": task.task, "target": task.target, "resolved_target": task.known.targets.first().map(|t| &t.id),
            "name": spec.map(|t| &t.name), "description": spec.map(|t| &t.description),
            "inputs": spec.map(|t| &t.inputs), "params": params,
            "paths": {
                "/kind/Workflow/task/target": "target id (empty for the default)",
                "/kind/Workflow/task/settings/<id>": "one value for the whole run",
                "/kind/Workflow/task/settings": "every value at once: how one marked \"hidden\" is added",
                "/kind/Workflow/task": "{\"addon\": …, \"task\": …} for another task; null: none (node_details then lists the \"offered\" ones)",
                "/kind/Workflow/range": "\"Auto\" or {\"Custom\": {\"first\": 1001, \"last\": 1100}}",
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gear_addon_live::job::{Kind, Listing, Port, Target, Task};
    use gear_addon_live::SettingSpec;

    #[test]
    fn workflow_details_for_a_task() {
        let spec = Task::new("clean", "Clean up", "1")
            .setting(SettingSpec::integer("steps", "Steps", 4, 1, 10).hint("Passes"))
            .setting(SettingSpec::choice("mode", "Mode", &["Soft", "Sharp"]).extra());
        let list = Listing { tasks: vec![spec], targets: vec![Target::new("farm", "Farm", "remote")] };
        let mut task = TaskParams::new("test.ai", &list, "clean").unwrap();
        assert_eq!(Engine::task_details(&task)["resolved_target"], "farm");
        task.target = "farm".into();
        task.settings.insert("steps".into(), json!(7));
        let details = Engine::task_details(&task);
        assert_eq!(details["addon"], "test.ai");
        assert_eq!(details["task"], "clean");
        assert_eq!(details["target"], "farm");
        assert_eq!(
            details["params"][0],
            json!({
                "name": "steps", "label": "Steps", "type": "integer", "path": "/kind/Workflow/task/settings/steps",
                "value": 7, "default": 4, "min": 1.0, "max": 10.0, "choices": [], "help": "Passes", "extra": false, "hidden": false
            })
        );
        let mode = &details["params"][1];
        assert_eq!(mode["choices"], json!(["Soft", "Sharp"]));
        assert_eq!(mode["value"], "Soft");
        assert_eq!(mode["hidden"], true);
        task.expose("mode");
        assert_eq!(Engine::task_details(&task)["params"][1]["hidden"], false);
    }

    #[test]
    fn a_farm_makes_a_result_only_where_every_machine_sees_it() {
        assert!(farm_cache_check(None).unwrap_err().contains("GEAR_COMP_CACHE"));
        assert!(farm_cache_check(Some("  ")).is_err());
        assert!(farm_cache_check(Some("//server/cache")).is_ok());
    }

    #[test]
    fn clip_hash_ignores_the_frame_shown() {
        let mut g = Graph::default();
        let rd = g.add("Read1", NodeKind::read(0, "X:/shot/plate.####.exr"), vec![], [0.0, 0.0]);
        let gr = g.add("Grade1", NodeKind::ColorGrade(Box::default()), vec![Some(rd), None], [0.0, 0.0]);
        let ch = |g: &Graph| clip_hash(g, gr, &[], None, &|p| p.to_string());
        let h0 = ch(&g);
        // another frame of the sequence: another source index, the same clip
        if let Some(NodeKind::Read { source, .. }) = g.get_mut(rd).map(|n| &mut n.kind) {
            *source = 5;
        }
        assert_eq!(ch(&g), h0);
        // a setting change: another clip
        g.get_mut(gr).unwrap().params[0] = 1.0;
        assert_ne!(ch(&g), h0);
        g.get_mut(gr).unwrap().params[0] = 0.0;
        assert_eq!(ch(&g), h0);
        // an animated setting: the curve counts, the value at the frame does not
        g.get_mut(gr).unwrap().anim.insert(
            "/params/0".into(),
            anim::Curve {
                keys: vec![anim::Key { frame: 1.0, value: 0.0, ..Default::default() }, anim::Key { frame: 10.0, value: 1.0, ..Default::default() }],
                ..Default::default()
            },
        );
        let h1 = ch(&g);
        assert_ne!(h1, h0);
        g.get_mut(gr).unwrap().params[0] = 0.5;
        assert_eq!(ch(&g), h1, "the value the curve gives at the frame is not the clip");
        // a disabled node, another path: another clip
        g.get_mut(gr).unwrap().disabled = true;
        assert_ne!(ch(&g), h1);
    }

    /// The files of a sequence over the range are part of the clip: a plate rendered again
    /// under the same names is another clip; the frames outside the range do not count.
    #[test]
    fn clip_hash_stamps_the_range_files() {
        let d = std::env::temp_dir().join(format!("adam_wf_cliphash_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let pattern = d.join("plate.####.exr").to_string_lossy().replace('\\', "/");
        // (the stamps are remembered for a second: forgotten after each write here)
        let write = |f: i32, text: &str| {
            std::fs::write(crate::seq::frame_path(&pattern, f), text).unwrap();
            forget_stamps();
        };
        for f in 1..=3 {
            write(f, &format!("frame {f}: {}", "x".repeat(f as usize)));
        }
        let mut g = Graph::default();
        let rd = g.add("Read1", NodeKind::read(0, pattern.clone()), vec![], [0.0, 0.0]);
        let resolve = |p: &str| p.to_string();
        let h12 = clip_hash(&g, rd, &[], Some((1, 2)), &resolve);
        assert_eq!(clip_hash(&g, rd, &[], Some((1, 2)), &resolve), h12, "stable");
        assert_ne!(clip_hash(&g, rd, &[], Some((1, 3)), &resolve), h12, "another range: other files");
        // frame 3 rewritten: the range 1-2 does not see it, the range 1-3 does
        write(3, "frame 3, rendered again");
        assert_eq!(clip_hash(&g, rd, &[], Some((1, 2)), &resolve), h12);
        let h13 = clip_hash(&g, rd, &[], Some((1, 3)), &resolve);
        write(2, "frame 2, rendered again (longer)");
        assert_ne!(clip_hash(&g, rd, &[], Some((1, 2)), &resolve), h12, "a re-rendered last frame of the range: another clip");
        // every file of the range is stamped: a frame in the middle counts too
        assert_ne!(clip_hash(&g, rd, &[], Some((1, 3)), &resolve), h13, "a re-rendered frame in the middle of the range: another clip");
        let h13 = clip_hash(&g, rd, &[], Some((1, 3)), &resolve);
        assert_eq!(clip_hash(&g, rd, &[], Some((1, 3)), &resolve), h13, "stable again");
        // a range reaching past the sequence: the missing frames count as missing, not as the
        // same clip as the frames that are there
        assert_ne!(clip_hash(&g, rd, &[], Some((1, 4)), &resolve), h13);
        // a frame offset shifts which files the range names
        if let Some(NodeKind::Read { frame_offset, .. }) = g.get_mut(rd).map(|n| &mut n.kind) {
            *frame_offset = 1;
        }
        assert_ne!(clip_hash(&g, rd, &[], Some((1, 2)), &resolve), h12);
        if let Some(NodeKind::Read { frame_offset, .. }) = g.get_mut(rd).map(|n| &mut n.kind) {
            *frame_offset = 0;
        }
        // a time node between the Read and the node: the whole sequence counts (frame 3 is
        // outside the range 1-2, yet reachable)
        let to = g.add("TimeOffset1", NodeKind::TimeOffset { offset: 1 }, vec![Some(rd)], [0.0, 0.0]);
        let s12 = clip_hash(&g, to, &[], Some((1, 2)), &resolve);
        assert_eq!(clip_hash(&g, to, &[], Some((1, 2)), &resolve), s12, "stable");
        write(3, "frame 3, rendered once more, longer");
        assert_ne!(clip_hash(&g, to, &[], Some((1, 2)), &resolve), s12, "behind a time node, a frame outside the range counts");
        assert!(
            shifts_time(&NodeKind::FrameHold(Box::default())) && shifts_time(&NodeKind::FrameRange(Box::default())) && !shifts_time(&NodeKind::Blur)
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Workflows upstream of a node come in the order their runs must take: the ones that feed
    /// another before it; disabled ones are left out.
    #[test]
    fn upstream_workflows_in_run_order() {
        let mut g = Graph::default();
        let rd = g.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let w = |g: &mut Graph, name: &str, inputs: Vec<Option<usize>>| g.add(name, NodeKind::Workflow(Box::default()), inputs, [0.0, 0.0]);
        let w1 = w(&mut g, "W1", vec![Some(rd)]);
        let w2 = w(&mut g, "W2", vec![Some(w1)]);
        let w3 = w(&mut g, "W3", vec![Some(w2)]);
        // W3 is fed by W2 (itself fed by W1) and by W1
        g.get_mut(w3).unwrap().inputs = vec![Some(w2), Some(w1)];
        let write = g.add("Write1", NodeKind::Dot, vec![Some(w3)], [0.0, 0.0]);
        assert_eq!(workflow_nodes_upstream(&g, write), vec![w1, w2, w3]);
        g.get_mut(w2).unwrap().disabled = true;
        assert_eq!(workflow_nodes_upstream(&g, write), vec![w1, w3]);
        assert_eq!(workflow_nodes_upstream(&g, rd), Vec::<usize>::new());
        // what the picture is not made of is not run: a Switch's other inputs, unless its choice
        // is animated, and what a disabled node ignores
        g.get_mut(w2).unwrap().disabled = false;
        let w4 = w(&mut g, "W4", vec![Some(rd)]);
        let sw = g.add("Switch1", NodeKind::Switch(Box::default()), vec![Some(w4), Some(w3)], [0.0, 0.0]);
        g.get_mut(write).unwrap().inputs = vec![Some(sw)];
        assert_eq!(workflow_nodes_upstream(&g, write), vec![w4]);
        let mut choice = anim::Curve::default();
        choice.set_key(1.0, 0.0);
        g.get_mut(sw).unwrap().anim.insert("/kind/Switch/which".into(), choice);
        assert_eq!(workflow_nodes_upstream(&g, write), vec![w4, w1, w2, w3]);
        g.get_mut(sw).unwrap().anim.clear();
        let merge = g.add("Merge1", NodeKind::Merge, vec![Some(w4), Some(w1), None], [0.0, 0.0]);
        g.get_mut(write).unwrap().inputs = vec![Some(merge)];
        assert_eq!(workflow_nodes_upstream(&g, write), vec![w4, w1]);
        g.get_mut(merge).unwrap().disabled = true;
        assert_eq!(workflow_nodes_upstream(&g, write), vec![w1], "a disabled Merge shows its B input");
    }

    /// A scene keeps an Add-on Task node whole on a machine without its add-on: the task, what was
    /// known of it, its settings, its range and its wires are written back to the letter.
    #[test]
    fn a_scene_keeps_its_workflow_node_to_the_letter() {
        let mut g = Graph::default();
        let color = crate::ConstantParams { color: [0.2, 0.3, 0.1, 1.0], width: 8, height: 8 };
        let plate = g.add("Plate", NodeKind::Constant(Box::new(color)), vec![], [0.0, 0.0]);
        let spec = Task::new("deblur", "Deblur", "1")
            .input(Port::new(Kind::Clip, "clip", "Clip", &["exr"]))
            .input(Port::new(Kind::Clip, "guide", "Guide", &["exr"]).optional())
            .input(Port::new(Kind::Mask, "mask", "Mask", &["exr"]).optional())
            .setting(SettingSpec::text("prompt", "Prompt", ""))
            .setting(SettingSpec::seed("seed", "Seed"));
        let list = Listing { tasks: vec![spec], targets: vec![Target::new("farm", "Farm", "remote")] };
        let mut task = TaskParams::new("no.such-addon", &list, "deblur").unwrap();
        task.settings.insert("prompt".into(), json!("a street at night, “wet” (rain)"));
        task.settings.insert("seed".into(), json!(123_456_789_012_345_678i64));
        let wp = WorkflowParams { range: Range::Custom { first: 1001, last: 1024 }, task: Some(Box::new(task)) };
        let wf = g.add("AIDeblur1", NodeKind::Workflow(Box::new(wp.clone())), vec![Some(plate), None, Some(plate)], [0.0, 120.0]);
        let text = g.file_text().unwrap();
        let again = Graph::from_ron_str(&text).expect("the scene opens");
        let node = again.get(wf).unwrap();
        assert_eq!(node.kind, NodeKind::Workflow(Box::new(wp)));
        assert_eq!(node.inputs, vec![Some(plate), None, Some(plate)]);
        assert_eq!(node.kind.input_names(), ["clip", "guide", "mask"]);
        assert_eq!(again.file_text().unwrap(), text, "saved again, the scene is the same text");
        assert_eq!(WorkflowParams::default().input_names(), ["A"]);
    }
}
