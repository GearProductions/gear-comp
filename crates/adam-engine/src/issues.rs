//! What is wrong with a node, in words. The graph badge, the first line of the Properties panel
//! and `node_details`' "issues" all read `Engine::node_issues`, for every node at every paint.
//! The cheap lookups (the missing reads of the frame, the knob expressions' failures, what the
//! window found) are read live; the checks that cost something (a Kernel's check and module, an
//! Expression's parse against its input's layers, an OCIO node's file, a Camera's file, a
//! ReadGeo's read) are memoised per node (`memoised`): they run again when the node's
//! fingerprint changes (an edit of it or upstream), and every couple of seconds otherwise, so a
//! file that appears or a compile that ends on the graphics card shows up soon without the disk
//! or the parser being asked at paint rate.

use crate::{kernel, knob_expr, ocio_node, Engine, Graph, Node, NodeKind, OcioMode};
use std::collections::HashMap;
use std::sync::{mpsc, Mutex};
use std::time::{Duration, Instant, SystemTime};

/// How much an issue matters: an error means the node does not do its job (the image passes
/// through, or is black); a warning is something to look at before rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Error,
    Warning,
}

/// One thing wrong with a node. `text` is English; the window translates it (`t_dyn`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Issue {
    pub severity: Severity,
    pub text: String,
}

impl Issue {
    pub fn error(text: impl Into<String>) -> Issue {
        Issue { severity: Severity::Error, text: text.into() }
    }

    pub fn warning(text: impl Into<String>) -> Issue {
        Issue { severity: Severity::Warning, text: text.into() }
    }
}

/// A memoised result holds this long while the node's fingerprint is the same: an edit shows at
/// once (the fingerprint changes), what changes outside the node (a file appearing, the driver
/// finishing a compile, a mesh read ending) within this time.
const MEMO_FOR: Duration = Duration::from_secs(2);
/// An entry nobody asked for in this long goes (a node deleted, a scene closed).
const MEMO_UNUSED: Duration = Duration::from_secs(20);
/// The memo is pruned this often, and sooner (once a second at most) when it grew past
/// `MEMO_MAX`; it is never cleared whole, so a huge scene never recomputes everything at once.
const MEMO_PRUNE_EVERY: Duration = Duration::from_secs(5);
const MEMO_MAX: usize = 4096;

struct MemoEntry {
    fingerprint: u64,
    at: Instant,
    used: Instant,
    issues: Vec<Issue>,
}

struct Memo {
    /// Per node and level (the graph's checks alone, or the engine's whole): (uid, engine).
    entries: HashMap<(u64, bool), MemoEntry>,
    pruned: Instant,
}

/// The slow checks kept.
static MEMO: Mutex<Option<Memo>> = Mutex::new(None);

/// `compute()`'s result for node `uid` at `level` (false: the graph's checks, true: the engine's),
/// kept while the node's `fingerprint` is the same and for `MEMO_FOR`; otherwise run again.
/// `compute` says whether its result is complete: one that waits on a disk lookup not answered
/// yet (`fs_state`) is given but not kept, so the next paint asks again. The computing happens
/// outside the lock.
fn memoised(uid: u64, level: bool, fingerprint: u64, compute: impl FnOnce() -> (Vec<Issue>, bool)) -> Vec<Issue> {
    let key = (uid, level);
    {
        let mut guard = MEMO.lock().unwrap_or_else(|p| p.into_inner());
        let memo = guard.get_or_insert_with(|| Memo { entries: HashMap::new(), pruned: Instant::now() });
        if let Some(e) = memo.entries.get_mut(&key) {
            if e.fingerprint == fingerprint && e.at.elapsed() < MEMO_FOR {
                e.used = Instant::now();
                return e.issues.clone();
            }
        }
    }
    let (issues, complete) = compute();
    let mut guard = MEMO.lock().unwrap_or_else(|p| p.into_inner());
    let memo = guard.get_or_insert_with(|| Memo { entries: HashMap::new(), pruned: Instant::now() });
    let now = Instant::now();
    if complete {
        memo.entries.insert(key, MemoEntry { fingerprint, at: now, used: now, issues: issues.clone() });
    }
    let since = now.duration_since(memo.pruned);
    if since > MEMO_PRUNE_EVERY || (memo.entries.len() > MEMO_MAX && since > Duration::from_secs(1)) {
        memo.entries.retain(|_, e| now.duration_since(e.used) < MEMO_UNUSED);
        memo.pruned = now;
    }
    issues
}

/// How many nodes the memo holds (tests).
#[cfg(test)]
fn memo_len() -> usize {
    MEMO.lock().unwrap_or_else(|p| p.into_inner()).as_ref().map(|m| m.entries.len()).unwrap_or(0)
}

// -------------------------------------------------------------------- the disk, off the thread --

/// What the disk said of a path at the last look (`fs_state`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileState {
    pub exists: bool,
    pub is_dir: bool,
    /// A folder that cannot be written to, or a read-only file.
    pub readonly: bool,
    pub modified: Option<SystemTime>,
    pub len: u64,
}

impl FileState {
    /// The file's date and size as one text (what `OcioParams::file_stamp` gives), "missing" for
    /// a file that is not there.
    pub fn stamp(&self) -> String {
        if self.exists {
            format!("{:?}|{}", self.modified, self.len)
        } else {
            "missing".into()
        }
    }
}

/// A path is looked at again this long after the last answer.
const PROBE_FOR: Duration = Duration::from_secs(2);
/// A path nobody asked about in this long is forgotten.
const PROBE_UNUSED: Duration = Duration::from_secs(30);
const PROBE_PRUNE_EVERY: Duration = Duration::from_secs(10);

struct ProbeEntry {
    state: Option<FileState>,
    /// When the look was last asked for, and last answered: asked after answered means one is
    /// under way.
    asked: Option<Instant>,
    answered: Option<Instant>,
    used: Instant,
}

struct Probes {
    entries: HashMap<String, ProbeEntry>,
    tx: mpsc::Sender<String>,
    pruned: Instant,
}

static PROBES: Mutex<Option<Probes>> = Mutex::new(None);

/// One look at `path` (the worker's).
fn look(path: &str) -> FileState {
    match std::fs::metadata(path) {
        Ok(m) => FileState {
            exists: true,
            is_dir: m.is_dir(),
            readonly: if m.is_dir() { adam_core::platform::dir_readonly(&m) } else { m.permissions().readonly() },
            modified: m.modified().ok(),
            len: m.len(),
        },
        Err(_) => FileState { exists: false, is_dir: false, readonly: false, modified: None, len: 0 },
    }
}

/// What the disk says of `path`, as of the last look: None until the first look has answered.
/// The looks happen on a thread of their own, one path at a time, so a slow or disconnected
/// share holds that thread and never the caller (the interface asks at paint rate); a path is
/// looked at again every `PROBE_FOR` while someone keeps asking.
pub fn fs_state(path: &str) -> Option<FileState> {
    let mut guard = PROBES.lock().unwrap_or_else(|p| p.into_inner());
    let probes = guard.get_or_insert_with(|| {
        let (tx, rx) = mpsc::channel::<String>();
        let _ = std::thread::Builder::new().name("disk-probes".into()).spawn(move || {
            for path in rx {
                let state = look(&path);
                let mut guard = PROBES.lock().unwrap_or_else(|p| p.into_inner());
                if let Some(e) = guard.as_mut().and_then(|p| p.entries.get_mut(&path)) {
                    e.state = Some(state);
                    e.answered = Some(Instant::now());
                }
            }
        });
        Probes { entries: HashMap::new(), tx, pruned: Instant::now() }
    });
    let now = Instant::now();
    let e = probes.entries.entry(path.to_string()).or_insert(ProbeEntry { state: None, asked: None, answered: None, used: now });
    e.used = now;
    let under_way = e.asked.is_some_and(|a| e.answered.is_none_or(|b| b < a));
    let stale = e.answered.is_none_or(|b| now.duration_since(b) >= PROBE_FOR);
    if !under_way && stale {
        e.asked = Some(now);
        let _ = probes.tx.send(path.to_string());
    }
    let state = e.state;
    if now.duration_since(probes.pruned) > PROBE_PRUNE_EVERY {
        probes.entries.retain(|_, e| now.duration_since(e.used) < PROBE_UNUSED);
        probes.pruned = now;
    }
    state
}

impl Graph {
    /// The checks the graph alone can make and that cost something (memoised by the callers): a
    /// type this build does not know, Kernel code the checker refuses, an OCIO node whose file or
    /// transform does not load. The disk is never asked here (`fs_state`): a file not looked at
    /// yet makes the result incomplete (false), computed again at the next paint.
    fn slow_issues(&self, n: &Node) -> (Vec<Issue>, bool) {
        let mut out = Vec::new();
        let mut complete = true;
        match &n.kind {
            NodeKind::Unknown { kind, .. } => {
                out.push(Issue::warning(format!(
                    "Node type unknown to this version of Gear Comp: {kind} (kept as it is; its first input passes through)"
                )));
            }
            NodeKind::Kernel(kp) => {
                if let Err(diags) = kernel::check_cached(&kp.source) {
                    out.extend(diags.iter().map(|d| Issue::error(d.short())));
                }
            }
            NodeKind::Ocio(p) if p.mode == OcioMode::File && !p.file.trim().is_empty() => match fs_state(&p.file) {
                None => complete = false,
                Some(s) if !s.exists => out.push(Issue::error(format!("file not found: {}", p.file))),
                // the plan (the LUT read and parsed) is built on a thread of its own the first time
                Some(s) => match ocio_node::status_background(p, &s.stamp()) {
                    None => complete = false,
                    Some(r) => out.extend(r.err().map(Issue::error)),
                },
            },
            NodeKind::Ocio(p) => out.extend(ocio_node::status(p).err().map(Issue::error)),
            // a track sized past what the tracker takes (a scene edited by hand) is left out of a run
            NodeKind::Tracker(tp) => out.extend(tp.tracks.iter().filter_map(|t| t.size_problem()).map(Issue::warning)),
            // without a baked texture the node does nothing: said on the node, not only in its panel
            NodeKind::Caustics(cp) if n.inputs.get(1).copied().flatten().is_none() => out.push(Issue::warning(if cp.usd.trim().is_empty() {
                "not baked yet, the image passes through: no USD scene (“From render” or “Open…”)"
            } else {
                "not baked yet, the image passes through: “Bake”, or connect a bake's Read to the texture input"
            })),
            _ => {}
        }
        (out, complete)
    }

    /// The checks that are lookups, read live: the knob expressions that fail (as of the last
    /// frame change), setting by setting.
    fn live_issues(&self, n: &Node) -> Vec<Issue> {
        let mut exprs: Vec<(&String, &String)> = self.expr_errors.iter().filter(|((uid, _), _)| *uid == n.uid).map(|((_, p), e)| (p, e)).collect();
        exprs.sort();
        exprs.into_iter().map(|(p, e)| Issue::error(format!("expression on {}: {e}", knob_expr::name_of(p)))).collect()
    }

    /// What is wrong with node `id` as far as the graph alone can tell: a type this build does not
    /// know, Kernel code the checker refuses, a knob expression that fails, an OCIO node whose
    /// file or transform does not load. `Engine::node_issues` adds what only the engine knows.
    pub fn node_issues(&self, id: usize) -> Vec<Issue> {
        let Some(n) = self.get(id) else { return Vec::new() };
        let mut out = memoised(n.uid, false, n.hash, || self.slow_issues(n));
        out.extend(self.live_issues(n));
        out
    }
}

impl Engine {
    /// The engine's checks that cost something (memoised by `node_issues`): a format held to the
    /// largest side drawn (the node's format asks its input's), a Kernel the graphics
    /// driver refused once compiled, an Expression's program against its input's layers, a
    /// ReadGeo whose last read failed, a Camera whose file is gone (asked of `fs_state`, never of
    /// the disk here: not looked at yet makes the result incomplete).
    fn slow_issues(&self, id: usize, n: &Node) -> (Vec<Issue>, bool) {
        let mut out = Vec::new();
        let mut complete = true;
        // a format typed past the largest side drawn (a zero too many in a width): held, and said
        if let Some((w, h)) = self.graph.format_held(id, &self.sources) {
            out.push(Issue::warning(format!("format held to {w} x {h} (the largest side drawn is {})", crate::warp::MAX_SIDE)));
        }
        match &n.kind {
            // the checker passed it: the driver may still have refused it once compiled
            NodeKind::Kernel(kp) => {
                if kernel::check_cached(&kp.source).is_ok() {
                    out.extend(self.kernel_errors(kp).iter().map(|d| Issue::error(d.short())));
                }
            }
            NodeKind::Expression(ep) => {
                if let Some(inp) = n.inputs.first().copied().flatten() {
                    if let Err(e) = self.expr_compile(ep, inp) {
                        out.push(Issue::error(if e.line > 0 { format!("line {}: {}", e.line, e.msg) } else { e.msg }));
                    }
                }
            }
            NodeKind::ReadGeo(gp) => {
                if let Some(e) = self.readgeo_error(gp) {
                    out.push(Issue::error(e));
                }
            }
            // the samples saved in the scene keep the camera working: a warning
            NodeKind::Camera(cp) if cp.use_file && !cp.file.is_empty() => {
                let file = self.resolve_path(&cp.file);
                // a render's sequence (a camera from EXR metadata): its folder (a frame
                // pattern is no file of its own)
                let pattern = crate::seq::is_pattern(&file);
                let probe = if pattern {
                    std::path::Path::new(&file).parent().map(|d| d.to_string_lossy().to_string()).unwrap_or_default()
                } else {
                    file.clone()
                };
                match fs_state(&probe) {
                    None => complete = false,
                    Some(s) if !s.exists || s.is_dir != pattern => {
                        out.push(Issue::warning(format!("camera file not found: {file} (the samples saved in the scene are used)")))
                    }
                    Some(_) => {}
                }
            }
            // the floor map is placed through the P pass: without it, one texel everywhere
            NodeKind::Caustics(cp) if n.inputs.get(1).copied().flatten().is_some() => {
                let aov = n.inputs.get(2).copied().flatten().or(n.inputs.first().copied().flatten());
                let layers = aov.map(|a| self.graph.layers(a, &self.sources)).unwrap_or_default();
                if !layers.is_empty() && !layers.iter().any(|l| l.name == cp.p_layer) {
                    out.push(Issue::error(format!(
                        "no {} layer on the aovs input (or the image when aovs is empty): the caustics cannot be placed; connect the render's Read itself",
                        cp.p_layer
                    )));
                }
            }
            _ => {}
        }
        (out, complete)
    }

    /// Everything wrong with node `id`: the graph's findings (`Graph::node_issues`), a Read's
    /// missing file or frame, a Kernel the graphics driver refused, an Expression's program
    /// against its input's layers, a ReadGeo whose last read failed, a Camera whose file is gone,
    /// and what the window found (`window_issues`). Errors first. Cheap enough for every node at
    /// every paint: lookups, the slow checks memoised on the node's fingerprint (`memoised`).
    pub fn node_issues(&self, id: usize) -> Vec<Issue> {
        let Some(n) = self.graph.get(id) else { return Vec::new() };
        let mut out = memoised(n.uid, true, n.hash, || {
            let (mut v, c1) = self.graph.slow_issues(n);
            let (w, c2) = self.slow_issues(id, n);
            v.extend(w);
            (v, c1 && c2)
        });
        out.extend(self.graph.live_issues(n));
        if let Some(m) = self.missing_reads.get(&id) {
            out.push(Issue::error(m.clone()));
        }
        // an OFX or add-on's node whose plug-in is missing or failed: why its input passes through; one
        // rendering in the background: it shows its last frame meanwhile
        if !n.disabled && matches!(n.kind, NodeKind::Ofx(_) | NodeKind::Addon(_)) {
            if let Some(e) = self.ofx_error(id) {
                out.push(Issue::error(e.to_string()));
            } else if self.ofx_rendering(id) {
                out.push(Issue::warning(crate::ofx_node::rendering_note(&n.kind)));
            }
        }
        // a PSD composed without its damaged layers: named (the rest shows)
        if let NodeKind::Read { source, .. } = &n.kind {
            if let Some(w) = self.sources.get(*source).and_then(|s| s.left_out()) {
                out.push(Issue::warning(w));
            }
        }
        // an EXR whose colour space is not one Gear Comp converts: said, never guessed
        if let NodeKind::Read { source, exr_space, .. } = &n.kind {
            if let Some(s) = self.sources.get(*source) {
                out.extend(s.exr_told(exr_space).into_iter().map(Issue::warning));
            }
        }
        if let Some(w) = self.window_issues.get(&id) {
            out.extend(w.iter().cloned());
        }
        // an Add-on Task: not run yet, its run failed, its workflow or server missing (a run under
        // way is progress, shown by the node's bar and panel, not a badge)
        if let NodeKind::Workflow(_) = &n.kind {
            out.extend(self.workflow_issues(id).into_iter().filter_map(|i| match i.severity {
                crate::workflow::Severity::Error => Some(Issue::error(i.text)),
                crate::workflow::Severity::Warning => Some(Issue::warning(i.text)),
                crate::workflow::Severity::Info => None,
            }));
        }
        // errors before warnings, each group in the order found
        out.sort_by_key(|i| i.severity);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{KernelParams, OcioMode, OcioParams};

    /// A Caustics node without a baked texture says so on the node (and what it lacks), and
    /// stops once a texture is connected.
    #[test]
    fn caustics_without_bake_warns() {
        let mut g = Graph::default();
        let src = g.add("Constant1", NodeKind::Constant(Default::default()), vec![], [0.0, 0.0]);
        let c = g.add("Caustics1", NodeKind::Caustics(Box::default()), vec![Some(src)], [0.0, 100.0]);
        let issues = g.node_issues(c);
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].severity, Severity::Warning);
        assert!(issues[0].text.contains("no USD scene"), "{}", issues[0].text);
        let tex = g.add("Read1", NodeKind::Constant(Default::default()), vec![], [100.0, 0.0]);
        assert!(g.connect(tex, c, 1));
        // the engine gives the node a new fingerprint when its inputs change
        g.get_mut(c).expect("node").hash = 1;
        assert!(g.node_issues(c).is_empty());
    }

    /// The memo answers from its copy while the node's fingerprint is the same, and runs the
    /// check again as soon as it changes.
    #[test]
    fn memo_runs_once_per_fingerprint() {
        let uid = crate::new_uid();
        let runs = std::cell::Cell::new(0);
        let ask = |fingerprint: u64| {
            memoised(uid, true, fingerprint, || {
                runs.set(runs.get() + 1);
                (vec![Issue::warning(format!("run {}", runs.get()))], true)
            })
        };
        assert_eq!(ask(1)[0].text, "run 1");
        assert_eq!(ask(1)[0].text, "run 1");
        assert_eq!(ask(1)[0].text, "run 1");
        assert_eq!(ask(2)[0].text, "run 2");
        assert_eq!(ask(2)[0].text, "run 2");
        assert_eq!(runs.get(), 2);
        // the graph's level and the engine's are kept apart
        assert_eq!(memoised(uid, false, 2, || (vec![Issue::error("graph")], true))[0].text, "graph");
        assert_eq!(ask(2)[0].text, "run 2");
        assert_eq!(runs.get(), 2);
        // an incomplete result (a disk look not answered yet) is given but not kept
        let other = crate::new_uid();
        let tries = std::cell::Cell::new(0);
        let pending = || {
            memoised(other, true, 1, || {
                tries.set(tries.get() + 1);
                (Vec::new(), false)
            })
        };
        assert!(pending().is_empty());
        assert!(pending().is_empty());
        assert_eq!(tries.get(), 2, "asked again while incomplete");
    }

    /// The memo is never cleared whole: many nodes stay memoised side by side, and entries
    /// nobody asks for any more are the ones that go.
    #[test]
    fn memo_keeps_many_nodes() {
        let uids: Vec<u64> = (0..MEMO_MAX + 100).map(|_| crate::new_uid()).collect();
        for &u in &uids {
            memoised(u, false, 1, || (vec![Issue::warning("x")], true));
        }
        let runs = std::cell::Cell::new(0);
        for &u in &uids {
            memoised(u, false, 1, || {
                runs.set(runs.get() + 1);
                (Vec::new(), true)
            });
        }
        assert_eq!(runs.get(), 0, "every node still memoised, nothing recomputed");
        assert!(memo_len() >= uids.len());
    }

    /// The disk is asked off the thread: nothing at first, then the answer, kept for a while;
    /// a missing file says so.
    #[test]
    fn fs_state_answers_from_its_thread() {
        let d = std::env::temp_dir().join(format!("adam_fs_state_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let file = d.join("a.txt");
        std::fs::write(&file, "hello").unwrap();
        let wait = |path: &str| {
            let t0 = Instant::now();
            loop {
                if let Some(s) = fs_state(path) {
                    return s;
                }
                assert!(t0.elapsed() < Duration::from_secs(10), "no answer for {path}");
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        let f = wait(&file.to_string_lossy());
        assert!(f.exists && !f.is_dir && f.len == 5 && f.modified.is_some());
        assert!(f.stamp().ends_with("|5"), "{}", f.stamp());
        let dir = wait(&d.to_string_lossy());
        assert!(dir.exists && dir.is_dir);
        let missing = wait(&d.join("nope.txt").to_string_lossy());
        assert!(!missing.exists);
        assert_eq!(missing.stamp(), "missing");
        // the answer is kept: asked again at once, it is there
        assert_eq!(fs_state(&file.to_string_lossy()), Some(f));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A Kernel whose code does not compile carries an error with the line; a sound one none.
    #[test]
    fn kernel_that_does_not_compile() {
        let mut g = Graph::default();
        let bad =
            KernelParams { source: "// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return nope(p);\n}\n".into(), ..Default::default() };
        let b = g.add("Kernel1", NodeKind::Kernel(Box::new(bad)), vec![None], [0.0, 0.0]);
        let good = KernelParams { source: "// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return A(p);\n}\n".into(), ..Default::default() };
        let k = g.add("Kernel2", NodeKind::Kernel(Box::new(good)), vec![None], [0.0, 100.0]);
        let issues = g.node_issues(b);
        assert!(!issues.is_empty());
        assert!(issues.iter().all(|i| i.severity == Severity::Error));
        assert!(issues[0].text.starts_with("line 3:"), "{}", issues[0].text);
        assert!(g.node_issues(k).is_empty());
        // the code fixed: the node's fingerprint changes (rehash), the error goes
        if let Some(NodeKind::Kernel(kp)) = g.get_mut(b).map(|n| &mut n.kind) {
            kp.source = "// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return A(p) * 2.0;\n}\n".into();
        }
        g.rehash(&[]);
        assert!(g.node_issues(b).is_empty());
    }

    /// An OCIO node whose LUT file is not there says so, once the disk has answered (the look
    /// is off the thread: the first paints have nothing), and the answer is kept, not repeated.
    #[test]
    fn ocio_file_missing() {
        let mut g = Graph::default();
        let p = OcioParams { mode: OcioMode::File, file: "no/such/folder/lut.cube".into(), ..Default::default() };
        let id = g.add("OCIOFileTransform1", NodeKind::Ocio(Box::new(p)), vec![None, None], [0.0, 0.0]);
        let t0 = Instant::now();
        let issues = loop {
            let v = g.node_issues(id);
            if !v.is_empty() {
                break v;
            }
            assert!(t0.elapsed() < Duration::from_secs(10), "the disk never answered");
            std::thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(issues.len(), 1, "{issues:?}");
        assert_eq!(issues[0].severity, Severity::Error);
        assert!(issues[0].text.contains("not found"), "{}", issues[0].text);
        assert_eq!(g.node_issues(id), issues);
        // the default conversion (ACEScg → ACEScg) is fine; a test exe with no shipped config
        // beside it (a bare `cargo test`, OCIO unset) lacks the config itself, nothing else
        let ok = g.add("OCIOColorSpace1", NodeKind::Ocio(Box::default()), vec![None, None], [0.0, 100.0]);
        let ok_issues = g.node_issues(ok);
        if crate::ocio_node::config_path().is_some() {
            assert!(ok_issues.is_empty(), "{ok_issues:?}");
        } else {
            assert!(ok_issues.iter().all(|i| i.text.starts_with("no OCIO config")), "{ok_issues:?}");
        }
    }

    /// An OCIO node whose LUT file exists but cannot be read as one: the plan is built on a
    /// thread of its own (the first paints say nothing), then its error shows and stays cached.
    #[test]
    fn ocio_lut_built_off_the_thread() {
        let d = std::env::temp_dir().join(format!("adam_ocio_lut_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let lut = d.join("bad.cube");
        std::fs::write(&lut, "this is not a LUT\n").unwrap();
        let mut g = Graph::default();
        let p = OcioParams { mode: OcioMode::File, file: lut.to_string_lossy().replace('\\', "/"), ..Default::default() };
        let id = g.add("OCIOFileTransform1", NodeKind::Ocio(Box::new(p.clone())), vec![None, None], [0.0, 0.0]);
        let t0 = Instant::now();
        let issues = loop {
            let v = g.node_issues(id);
            if !v.is_empty() {
                break v;
            }
            assert!(t0.elapsed() < Duration::from_secs(20), "the plan never came back");
            std::thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(issues.len(), 1, "{issues:?}");
        assert_eq!(issues[0].severity, Severity::Error);
        assert!(!issues[0].text.contains("not found"), "the file is there: {}", issues[0].text);
        // the plan is in the cache now: the interface's thread gets it at once
        let stamp = fs_state(&p.file).unwrap().stamp();
        assert!(ocio_node::status_background(&p, &stamp).is_some_and(|r| r.is_err()));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A node type of a newer build is a warning; a knob expression that fails names the setting
    /// (read live: no memo in the way).
    #[test]
    fn unknown_type_and_knob_expression() {
        let mut g = Graph::default();
        let u = g.add("Future1", NodeKind::Unknown { kind: "FutureMatte".into(), ron: "FutureMatte".into(), inputs: 1 }, vec![None], [0.0, 0.0]);
        let issues = g.node_issues(u);
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].severity, Severity::Warning);
        assert!(issues[0].text.contains("FutureMatte"));
        let b = g.add("Blur1", NodeKind::Blur, vec![None, None], [0.0, 100.0]);
        g.set_expression(b, "/params/0", "frame * 2").unwrap();
        g.apply_anim(1.0);
        assert!(g.node_issues(b).is_empty());
        // a reference to a node that does not exist fails at every frame
        g.set_expression(b, "/params/0", "Nobody.size").unwrap();
        g.apply_anim(1.0);
        let issues = g.node_issues(b);
        assert_eq!(issues.len(), 1, "{issues:?}");
        assert!(issues[0].text.starts_with("expression on params[0]: "), "{}", issues[0].text);
    }
}
