//! OFX node: an instance of an OpenFX image effect plug-in (found by the scan of the plug-in
//! folders, crate adam-ofx). The plug-in renders in a host process of its own (one per plug-in
//! binary, `adam_ofx::client`): the node's inputs are read back from the graphics card straight
//! into the frame file that process maps, its output read from that file into tiles. A plug-in
//! missing from this computer, one that fails or crashes, leaves the node passing its first
//! input through, with the reason on the node. In the window the plug-in renders on a worker
//! thread (`Engine::ofx_async`): the viewer keeps its last frame meanwhile and never waits.
//!
//! What plug-ins receive: the node's inputs in Gear Comp's working space (scene-linear ACEScg),
//! as they are, RGBA 32-bit float premultiplied (alpha alone for a clip that asks for it), in
//! the node's format (an input of another size is laid at the bottom left, cut or padded with
//! transparent black), the whole frame at the viewer's level (render scale 1, 1/2, 1/4…). Their
//! output is kept in the node's format.
//!
//! A node of an add-on (`NodeKind::Addon`) is the same to the engine: only what renders its frame
//! differs (addon_programs.rs).

use crate::*;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// The settings of an OFX node, and of an add-on's node.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct OfxParams {
    /// The plug-in's identifier (`com.example.blur`); of an add-on's node, the add-on's and the
    /// node's (`gear.tone-curve/curve`).
    pub plugin: String,
    /// Its version when the node was made (major, minor).
    pub version: [u32; 2],
    /// Its label then (shown when the plug-in is missing from this machine).
    pub label: String,
    /// The plug-in's parameter values by name (animatable numbers:
    /// `/kind/Ofx/values/<name>/Number/<i>`, or `/kind/Addon/...`). A parameter absent here has its default.
    pub values: BTreeMap<String, OfxValue>,
    /// The context it is used in (Filter, General, Generator; empty: the plug-in's first).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub context: String,
    /// Its input clips (the node's inputs), in the plug-in's order; empty: one input.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<String>,
}

/// One parameter value of a plug-in.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum OfxValue {
    /// Numbers: one, or several for 2D / 3D / colour parameters (whole numbers for integers,
    /// choices).
    Number(Vec<f64>),
    Bool(bool),
    Text(String),
}

impl OfxParams {
    /// "com.example.blur v1.2".
    pub fn id_version(&self) -> String {
        format!("{} v{}.{}", self.plugin, self.version[0], self.version[1])
    }

    /// The node's input names: the main clip ("Source") unnamed, the others by their clip's
    /// name (lower case).
    pub fn input_names(&self) -> &'static [&'static str] {
        type Known = Vec<(Vec<String>, &'static [&'static str])>;
        static NAMES: Mutex<Known> = Mutex::new(Vec::new());
        if self.inputs.is_empty() {
            return &[""];
        }
        let mut known = NAMES.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((_, s)) = known.iter().find(|(k, _)| *k == self.inputs) {
            return s;
        }
        let names: Vec<&'static str> = self
            .inputs
            .iter()
            .enumerate()
            .map(|(i, n)| if i == 0 || n == "Source" { "" } else { &*Box::leak(n.to_lowercase().into_boxed_str()) })
            .collect();
        let s: &'static [&'static str] = Box::leak(names.into_boxed_slice());
        known.push((self.inputs.clone(), s));
        s
    }
}

/// The JSON pointer piece of a name (`~` and `/` escaped).
fn pointer_piece(s: &str) -> String {
    s.replace('~', "~0").replace('/', "~1")
}

/// The animation path of component `k` of parameter `name` of a node of this kind.
pub fn anim_path(kind: &NodeKind, name: &str, k: usize) -> String {
    let kind = if matches!(kind, NodeKind::Addon(_)) { "Addon" } else { "Ofx" };
    format!("/kind/{kind}/values/{}/Number/{k}", pointer_piece(name))
}

/// A parameter's value for the plug-in: the node's, else the description's default.
fn param_value(p: &adam_ofx::ParamDesc, v: Option<&OfxValue>) -> Option<adam_ofx::proto::ParamValue> {
    use adam_ofx::proto::ParamValue as P;
    if let Some(v) = v {
        return Some(match v {
            OfxValue::Number(n) => P::Number(n.clone()),
            OfxValue::Bool(b) => P::Bool(*b),
            OfxValue::Text(t) => P::Text(t.clone()),
        });
    }
    match &p.default {
        serde_json::Value::Bool(b) => Some(P::Bool(*b)),
        serde_json::Value::Number(n) => Some(P::Number(vec![n.as_f64()?])),
        serde_json::Value::Array(a) => Some(P::Number(a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect())),
        serde_json::Value::String(s) => Some(P::Text(s.clone())),
        _ => None,
    }
}

/// The types whose values Gear Comp holds and gives (the others: groups, pages, buttons,
/// custom, parametric, bytes).
pub fn holds_value(kind: &str) -> bool {
    matches!(
        kind,
        "Double" | "Integer" | "Boolean" | "Choice" | "StrChoice" | "RGB" | "RGBA" | "Double2D" | "Integer2D" | "Double3D" | "Integer3D" | "String"
    )
}

/// The note on a node while its plug-in, or its add-on, renders in the background.
pub fn rendering_note(kind: &NodeKind) -> &'static str {
    if matches!(kind, NodeKind::Addon(_)) {
        "Add-on rendering…"
    } else {
        "OpenFX plug-in rendering…"
    }
}

/// The longest animation sent to a plug-in, in frames (the value on each frame).
const MAX_ANIM_FRAMES: i64 = 20_000;

/// The last result of an OFX node at one level: (its key, `Engine::ofx_key`, the tiles). One per
/// level: the viewer, the histogram and a thumbnail ask for different ones at the same time.
pub(crate) type OfxFrame = (u64, Arc<TiledData>);

/// A raw pointer handed to the decoding threads (each writes its own pixels).
#[derive(Clone, Copy)]
struct Px(*mut f32);
// SAFETY: the threads write disjoint pixels of a buffer that outlives them
unsafe impl Send for Px {}
unsafe impl Sync for Px {}

impl Px {
    /// The pointer (a method: a closure calling it captures the whole `Px`, which may cross
    /// threads, not its raw pointer field).
    fn ptr(&self) -> *mut f32 {
        self.0
    }
}

/// What a plug-in's frame needs, owned: the render may run on a worker thread.
pub(crate) struct OfxPrepared {
    /// The node's uid.
    node: u64,
    binary: std::path::PathBuf,
    index: usize,
    context: String,
    instance: u64,
    time: f64,
    scale: f64,
    full: (u32, u32),
    size: (u32, u32),
    /// The node feeding each input clip, if any.
    inputs: Vec<Option<usize>>,
    params: Vec<adam_ofx::proto::ParamIn>,
    fps: f64,
    range: (f64, f64),
}

impl OfxPrepared {
    fn job(&self) -> adam_ofx::client::Job<'_> {
        adam_ofx::client::Job {
            binary: &self.binary,
            index: self.index,
            context: &self.context,
            instance: self.instance,
            time: self.time,
            scale: self.scale,
            full: self.full,
            size: self.size,
            connected: self.inputs.iter().map(Option::is_some).collect(),
            params: self.params.clone(),
            fps: self.fps,
            range: self.range,
        }
    }
}

/// A frame's outcome: its tiles and the plug-in's messages, or (why, try again without a change).
type OfxOutcome = Result<(TiledData, Vec<String>), (String, bool)>;

/// A frame rendering on a worker thread (`Engine::ofx_async`).
pub(crate) struct OfxJob {
    key: u64,
    level: u32,
    node: usize,
    name: String,
    handle: std::thread::JoinHandle<OfxOutcome>,
}

impl Engine {
    /// The node's instance in its host process: one per node (its uid), per plug-in and context.
    fn ofx_instance(node: &Node, op: &OfxParams, context: &str) -> u64 {
        let h = blake3::hash(format!("{}|{}|{}", node.uid, op.plugin, context).as_bytes());
        u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap_or([0; 8]))
    }

    /// What a frame of node `n` depends on: its settings and animation, its inputs' images, the
    /// frame and rate, its format and the level. Not its own hash: that one also counts the
    /// frames that came back from the workers (`Graph::ofx_gen`).
    fn ofx_key(&self, n: usize, node: &Node, op: &OfxParams, level: u32) -> u64 {
        let mut h = blake3::Hasher::new();
        h.update(serde_json::to_string(op).unwrap_or_default().as_bytes());
        h.update(serde_json::to_string(&node.anim).unwrap_or_default().as_bytes());
        for i in &node.inputs {
            match i.and_then(|j| self.graph.get(j)) {
                Some(j) => h.update(&j.hash.to_le_bytes()),
                None => h.update(b"-"),
            };
        }
        let (w, hh) = self.graph.size(n, &self.sources);
        h.update(&self.graph.frame.to_le_bytes());
        h.update(&self.graph.fps.to_le_bytes());
        h.update(&[w.to_le_bytes(), hh.to_le_bytes(), level.to_le_bytes()].concat());
        h.update(&[node.disabled as u8]);
        u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap_or([0; 8]))
    }

    /// Whether plug-ins render on worker threads now: in the window (`ofx_async`), never for an
    /// exact export (a Write, the farm) which needs the frame itself.
    fn ofx_in_background(&self) -> bool {
        self.ofx_async && !self.exact
    }

    /// Evaluates the missing tiles of OFX node `n` (layer rgba): the plug-in's whole frame,
    /// rendered once per key and level, then cut into tiles. On failure the input passes
    /// through and the reason goes on the node. In the background (`ofx_async`), a frame not
    /// rendered yet starts on a worker thread and the node shows its last frame at this level
    /// (or its input) meanwhile, with a "rendering" note; `ofx_poll` takes the frame when it is
    /// done and the node is evaluated again.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ofx_eval(
        &mut self,
        n: usize,
        node: &Node,
        op: &OfxParams,
        level: u32,
        missing: &[(usize, TileCoord)],
        key_of: &dyn Fn(TileCoord) -> TileKey,
        out: &mut [TileRef],
        pass_input: Option<usize>,
    ) {
        let key = self.ofx_key(n, node, op, level);
        let show = |e: &mut Engine, data: Option<Arc<TiledData>>, out: &mut [TileRef]| match data {
            Some(data) => {
                let mut items: Vec<(u32, &[u32])> = Vec::with_capacity(missing.len());
                for (i, t) in missing {
                    let Some(r) = e.alloc_ref(key_of(*t), false) else { continue };
                    items.push((r[0], &data.tile(*t)[..SLOT_U32 as usize]));
                    out[*i] = r;
                    e.stats.uploads += 1;
                }
                e.upload_batch(&items);
            }
            None => {
                let tiles: Vec<TileCoord> = missing.iter().map(|(_, t)| *t).collect();
                if let Some(i) = pass_input {
                    let refs = e.eval(i, RGBA, level, &tiles);
                    for ((k, _), r) in missing.iter().zip(refs) {
                        out[*k] = r;
                    }
                }
            }
        };
        let at = (node.uid, level);
        if let Some((k, d)) = self.ofx_frames.get(&at) {
            if *k == key {
                let d = d.clone();
                self.ofx_rendering.remove(&n);
                return show(self, Some(d), out);
            }
        }
        if self.ofx_failed.get(&at) == Some(&key) {
            return show(self, None, out);
        }
        if !self.ofx_in_background() {
            let data = match self.ofx_prepare(n, node, op, level).and_then(|p| self.ofx_render_now(&node.name, level, p)) {
                Ok(d) => {
                    let d = Arc::new(d);
                    self.ofx_errors.remove(&n);
                    self.ofx_failed.remove(&at);
                    self.ofx_frames.insert(at, (key, d.clone()));
                    Some(d)
                }
                Err((e, retry)) => {
                    self.ofx_failed_with(n, &node.name, e, retry);
                    if !retry {
                        self.ofx_failed.insert(at, key);
                    }
                    None
                }
            };
            return show(self, data, out);
        }
        // in the background: one frame at a time per node; a newer one waits for it (the
        // node is evaluated again when it is done, `ofx_poll`), never a queue
        if !self.ofx_jobs.contains_key(&node.uid) {
            match self.ofx_prepare(n, node, op, level) {
                Ok(p) => self.ofx_launch(n, node, key, level, p),
                Err((e, retry)) => {
                    self.ofx_failed_with(n, &node.name, e, retry);
                    if !retry {
                        self.ofx_failed.insert(at, key);
                    }
                    return show(self, None, out);
                }
            }
        }
        self.ofx_rendering.insert(n);
        let last = self.ofx_frames.get(&at).map(|(_, d)| d.clone());
        show(self, last, out)
    }

    /// Records why node `n` passes its input through; a reason worth another try (the scan
    /// still running) makes it wait for the scan.
    fn ofx_failed_with(&mut self, n: usize, name: &str, e: String, retry: bool) {
        if self.ofx_errors.get(&n) != Some(&e) {
            adam_core::session_log::line("ofx", &format!("{name}: {e}"));
        }
        self.ofx_errors.insert(n, e);
        if retry {
            self.ofx_waiting_scan.insert(n);
        }
    }

    /// Everything node `n`'s frame at `level` needs. Err: (why, whether the next evaluation
    /// should try again without a change).
    fn ofx_prepare(&mut self, n: usize, node: &Node, op: &OfxParams, level: u32) -> Result<OfxPrepared, (String, bool)> {
        let addon = matches!(node.kind, NodeKind::Addon(_));
        let plugins = match adam_ofx::registry::get() {
            // the manifests describe the add-ons' nodes: they never wait for the scan
            _ if addon => {
                crate::addons::start();
                adam_ofx::registry::added()
            }
            Some(p) => p,
            None if adam_ofx::registry::scanning() => return Err(("OpenFX plug-ins are still being looked for".into(), true)),
            None => {
                // a program that never scanned (a command-line render): the add-ons' bundles first
                crate::addons::start();
                adam_ofx::registry::get_or_scan(Some(adam_core::platform::data_dir().join("ofx_plugins.json")))
            }
        };
        let Some(desc) = adam_ofx::registry::find(&plugins, &op.plugin, op.version[0]) else {
            let why = if addon {
                format!("The add-on of this node ({}) is not installed, or is switched off: the image passes through", op.id_version())
            } else {
                format!("OpenFX plug-in {} not found on this computer: the image passes through", op.id_version())
            };
            return Err((why, false));
        };
        let context = if op.context.is_empty() { desc.context.clone() } else { op.context.clone() };
        let clips: Vec<String> =
            if op.inputs.is_empty() { desc.clips.iter().filter(|c| c.name != "Output").map(|c| c.name.clone()).collect() } else { op.inputs.clone() };
        let inputs: Vec<Option<usize>> = (0..clips.len()).map(|i| node.inputs.get(i).copied().flatten()).collect();
        let (w, h) = self.graph.size(n, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        if lw == 0 || lh == 0 {
            return Err(("empty format".into(), false));
        }
        // the parameters, their animation sampled on whole frames
        let mut params = Vec::new();
        for p in desc.params.iter().filter(|p| holds_value(&p.kind)) {
            let Some(value) = param_value(p, op.values.get(&p.name)) else { continue };
            let anim = match &value {
                adam_ofx::proto::ParamValue::Number(v) => self.ofx_anim(node, &p.name, v),
                _ => None,
            };
            params.push(adam_ofx::proto::ParamIn { name: p.name.clone(), value, anim });
        }
        let fps = if self.graph.fps > 0.0 { self.graph.fps as f64 } else { 25.0 };
        let range = self.graph.in_out.or(self.graph.anim_range).unwrap_or((1, 100));
        self.ofx_forget_deleted();
        // the inputs computed first: an input that is itself rendered by a plug-in of the same
        // binary renders now, not while its host process is busy with this frame
        for j in inputs.iter().flatten() {
            let (iw, ih) = self.graph.size(*j, &self.sources);
            let (jw, jh) = level_size(iw, ih, level);
            let (gx, gy) = tile_grid(jw, jh);
            let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
            let _ = self.eval(*j, RGBA, level, &tiles);
        }
        Ok(OfxPrepared {
            node: node.uid,
            binary: std::path::PathBuf::from(&desc.binary_path),
            index: desc.index,
            instance: Self::ofx_instance(node, op, &context),
            context,
            time: self.graph.frame as f64,
            scale: 1.0 / (1u64 << level.min(30)) as f64,
            full: (w, h),
            size: (lw, lh),
            inputs,
            params,
            fps,
            range: (range.0 as f64, range.1 as f64),
        })
    }

    /// Renders a prepared frame on this thread, the inputs read back from the card straight
    /// into the host's frame file.
    fn ofx_render_now(&mut self, name: &str, level: u32, p: OfxPrepared) -> Result<TiledData, (String, bool)> {
        let t0 = std::time::Instant::now();
        let (mut t_read, mut t_tiles) = (0.0, 0.0);
        let mut data: Option<TiledData> = None;
        let size = p.size;
        let job = p.job();
        let done = crate::addon_programs::render(
            &job,
            p.node,
            |i, px| {
                let t = std::time::Instant::now();
                if let Some(Some(j)) = p.inputs.get(i) {
                    self.ofx_read_input(*j, level, size, px);
                }
                t_read += t.elapsed().as_secs_f64();
            },
            |px| {
                let t = std::time::Instant::now();
                data = Some(ofx_tiles(px, size.0, size.1));
                t_tiles = t.elapsed().as_secs_f64();
            },
        )
        .map_err(|e| (e, false))?;
        for m in &done.messages {
            adam_core::session_log::line("ofx", &format!("{name}: {m}"));
        }
        if std::env::var_os("GEAR_COMP_PROF").is_some() {
            eprintln!(
                "ofx {name} {}x{}: {:.1} ms (inputs read back {:.1} ms, request {:.1} ms of which plug-in {:.1} ms, output to tiles {:.1} ms{})",
                size.0,
                size.1,
                t0.elapsed().as_secs_f64() * 1e3,
                t_read * 1e3,
                done.round_trip.as_secs_f64() * 1e3,
                done.plugin.as_secs_f64() * 1e3,
                t_tiles * 1e3,
                if done.started { ", host started" } else { "" }
            );
        }
        data.ok_or_else(|| ("the plug-in gave no image".to_string(), false))
    }

    /// Starts a prepared frame on a worker thread: the inputs read back from the card here (the
    /// card is this thread's), the plug-in's render and the output's tiles there.
    fn ofx_launch(&mut self, n: usize, node: &Node, key: u64, level: u32, p: OfxPrepared) {
        let t0 = std::time::Instant::now();
        let floats = p.size.0 as usize * p.size.1 as usize * 4;
        let mut pixels: Vec<Option<Vec<f32>>> = Vec::with_capacity(p.inputs.len());
        for j in p.inputs.clone() {
            pixels.push(j.map(|j| {
                let mut v = vec![0f32; floats];
                self.ofx_read_input(j, level, p.size, &mut v);
                v
            }));
        }
        let read_ms = t0.elapsed().as_secs_f64() * 1e3;
        let name = node.name.clone();
        let worker_name = name.clone();
        let spawned = std::thread::Builder::new().name("ofx-render".into()).spawn(move || -> OfxOutcome {
            let t0 = std::time::Instant::now();
            let mut data: Option<TiledData> = None;
            let size = p.size;
            let done = crate::addon_programs::render(
                &p.job(),
                p.node,
                |i, px| {
                    if let Some(Some(v)) = pixels.get(i) {
                        px.copy_from_slice(v);
                    }
                },
                |px| data = Some(ofx_tiles(px, size.0, size.1)),
            )
            .map_err(|e| (e, false))?;
            if std::env::var_os("GEAR_COMP_PROF").is_some() {
                eprintln!(
                    "ofx {worker_name} {}x{} (worker): {:.1} ms (inputs read back on the viewer's thread {read_ms:.1} ms, request {:.1} ms of which plug-in {:.1} ms{})",
                    size.0,
                    size.1,
                    t0.elapsed().as_secs_f64() * 1e3,
                    done.round_trip.as_secs_f64() * 1e3,
                    done.plugin.as_secs_f64() * 1e3,
                    if done.started { ", host started" } else { "" }
                );
            }
            Ok((data.ok_or_else(|| ("the plug-in gave no image".to_string(), false))?, done.messages))
        });
        match spawned {
            Ok(handle) => {
                self.ofx_jobs.insert(node.uid, OfxJob { key, level, node: n, name, handle });
            }
            Err(e) => self.ofx_failed_with(n, &node.name, format!("cannot start the render thread: {e}"), false),
        }
    }

    /// Takes the frames the workers finished (called as each frame of the window begins): the
    /// newest frame of each node replaces what it shows, and the node is evaluated again (its
    /// hash changes through `Graph::ofx_gen`). A frame made for settings changed since is shown
    /// until the one for the new settings, started then, arrives. Nodes waiting for the scan of
    /// the plug-ins are evaluated again once it is done.
    pub(crate) fn ofx_poll(&mut self) {
        if !self.ofx_waiting_scan.is_empty() && !adam_ofx::registry::scanning() {
            for n in std::mem::take(&mut self.ofx_waiting_scan) {
                self.ofx_errors.remove(&n);
                *self.graph.ofx_gen.entry(n).or_insert(0) += 1;
            }
        }
        let done: Vec<u64> = self.ofx_jobs.iter().filter(|(_, j)| j.handle.is_finished()).map(|(u, _)| *u).collect();
        for uid in done {
            let Some(job) = self.ofx_jobs.remove(&uid) else { continue };
            let outcome = job.handle.join().unwrap_or_else(|_| Err(("the render thread stopped on an error".into(), false)));
            self.ofx_rendering.remove(&job.node);
            // the node gone (or its slot reused by another): nothing to show
            if self.graph.get(job.node).map(|nd| nd.uid) != Some(uid) {
                continue;
            }
            match outcome {
                Ok((data, messages)) => {
                    for m in &messages {
                        adam_core::session_log::line("ofx", &format!("{}: {m}", job.name));
                    }
                    self.ofx_errors.remove(&job.node);
                    self.ofx_failed.remove(&(uid, job.level));
                    self.ofx_frames.insert((uid, job.level), (job.key, Arc::new(data)));
                }
                Err((e, retry)) => {
                    self.ofx_failed_with(job.node, &job.name, e, retry);
                    if !retry {
                        self.ofx_failed.insert((uid, job.level), job.key);
                    }
                }
            }
            *self.graph.ofx_gen.entry(job.node).or_insert(0) += 1;
        }
    }

    /// Whether plug-in frames are rendering in the background, or nodes wait for the scan of
    /// the plug-ins: the window keeps refreshing to show them as soon as they come.
    pub fn ofx_busy(&self) -> bool {
        !self.ofx_jobs.is_empty() || !self.ofx_waiting_scan.is_empty()
    }

    /// Whether OFX node `n` is rendering its frame in the background (it shows its last one).
    pub fn ofx_rendering(&self, n: usize) -> bool {
        self.ofx_rendering.contains(&n) && !self.ofx_jobs.is_empty()
    }

    /// The animation of a numeric parameter: its components' curves sampled on every frame
    /// between its first and last keys (None without keys).
    fn ofx_anim(&self, node: &Node, name: &str, current: &[f64]) -> Option<adam_ofx::proto::AnimIn> {
        let curves: Vec<Option<&Curve>> =
            (0..current.len()).map(|k| node.anim.get(&anim_path(&node.kind, name, k)).filter(|c| !c.keys.is_empty() && !c.has_expr())).collect();
        if curves.iter().all(Option::is_none) {
            return None;
        }
        let mut keys: Vec<f64> = curves.iter().flatten().flat_map(|c| c.keys.iter().map(|k| k.frame as f64)).collect();
        keys.sort_by(f64::total_cmp);
        keys.dedup_by(|a, b| (*a - *b).abs() < 1e-3);
        let first = keys.first()?.floor() as i64;
        let last = (keys.last()?.ceil() as i64).min(first + MAX_ANIM_FRAMES);
        let samples =
            (first..=last).map(|f| curves.iter().zip(current).map(|(c, v)| c.map(|c| c.eval(f as f32) as f64).unwrap_or(*v)).collect()).collect();
        Some(adam_ofx::proto::AnimIn { first: first as f64, samples, keys })
    }

    /// Node `j`'s rgba at `level`, written into `px` (RGBA floats, `size`, rows bottom to top):
    /// read back from the card tile by tile, laid at the bottom left, transparent black where
    /// it does not reach.
    fn ofx_read_input(&mut self, j: usize, level: u32, size: (u32, u32), px: &mut [f32]) {
        use rayon::prelude::*;
        let (iw, ih) = self.graph.size(j, &self.sources);
        let (jw, jh) = level_size(iw, ih, level);
        if (jw, jh) != size {
            px.fill(0.0);
        }
        let (gx, gy) = tile_grid(jw, jh);
        let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        let refs = self.eval(j, RGBA, level, &tiles);
        let (lw, lh) = size;
        let dst = Px(px.as_mut_ptr());
        let t = TILE;
        let slot = SLOT_U32 as usize;
        // every slot of the image copied into one buffer, decoded from it where it is mapped
        let parts: usize = refs
            .iter()
            .map(|r| {
                if r[0] == NONE {
                    0
                } else if r[1] == NONE {
                    1
                } else {
                    2
                }
            })
            .sum();
        let mut at = Vec::with_capacity(refs.len());
        let mut next = 0usize;
        for r in &refs {
            at.push(next);
            next += if r[0] == NONE {
                0
            } else if r[1] == NONE {
                1
            } else {
                2
            };
        }
        let decode = |words: &[u32]| {
            tiles.par_iter().zip(refs.par_iter()).zip(at.par_iter()).for_each(|((tc, r), &k)| {
                if r[0] == NONE {
                    return;
                }
                let d0 = &words[k * slot..(k + 1) * slot];
                let d1 = (r[1] != NONE).then(|| &words[(k + 1) * slot..(k + 2) * slot]);
                let dst = dst.ptr();
                let (x0, x1) = (tc.tx * t, ((tc.tx + 1) * t).min(jw).min(lw));
                for y in tc.ty * t..((tc.ty + 1) * t).min(jh) {
                    // OpenFX rows go up from the bottom: the input's last row is row 0
                    let oy = jh - 1 - y;
                    if oy >= lh || x0 >= x1 {
                        continue;
                    }
                    if d1.is_none() {
                        // a half tile's row is the RGBA row itself: converted in one go
                        use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
                        let n = (x1 - x0) as usize * 4;
                        let halves: &[u16] = bytemuck::cast_slice(d0);
                        let src = &halves[((y - tc.ty * t) * t) as usize * 4..][..n];
                        // SAFETY: this tile's pixels of row `oy`, inside `px`, written by it alone
                        let row = unsafe { std::slice::from_raw_parts_mut(dst.add((oy as usize * lw as usize + x0 as usize) * 4), n) };
                        src.reinterpret_cast::<half::f16>().convert_to_f32_slice(row);
                        continue;
                    }
                    for x in x0..x1 {
                        let i = ((y - tc.ty * t) * t + (x - tc.tx * t)) as usize;
                        let v = crate::vectorblur::vb_raw(d1.is_some(), d0, d1, i);
                        let o = (oy as usize * lw as usize + x as usize) * 4;
                        // SAFETY: each pixel is written by the one tile that covers it, inside `px`
                        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), dst.add(o), 4) };
                    }
                }
            });
        };
        if parts > 0 {
            self.end_frame();
            let need = SLOT_BYTES * parts as u64;
            let staging = match self.ofx_staging.take() {
                Some(b) if b.size() >= need => b,
                _ => self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ofx input readback"),
                    size: need,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            };
            let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ofx input readback") });
            for (r, &k) in refs.iter().zip(&at) {
                for (p, &s) in r.iter().take_while(|s| **s != NONE).enumerate() {
                    let b = (s / self.slots_per_buffer) as usize;
                    let local = (s % self.slots_per_buffer) as u64;
                    enc.copy_buffer_to_buffer(&self.pools[b], local * SLOT_BYTES, &staging, (k + p) as u64 * SLOT_BYTES, SLOT_BYTES);
                }
            }
            self.queue.submit(Some(enc.finish()));
            let state = Arc::new(std::sync::atomic::AtomicU8::new(0));
            let st = state.clone();
            staging
                .slice(..need)
                .map_async(wgpu::MapMode::Read, move |r| st.store(if r.is_ok() { 1 } else { 2 }, std::sync::atomic::Ordering::Release));
            let waited = self.wait_gpu();
            if waited.is_ok() && state.load(std::sync::atomic::Ordering::Acquire) == 1 {
                if let Ok(view) = staging.slice(..need).get_mapped_range() {
                    decode(bytemuck::cast_slice::<u8, u32>(&view));
                }
                staging.unmap();
                self.ofx_staging = Some(staging);
            } else {
                self.gpu.record_error("reading an OFX node's input back from the graphics card failed".into());
            }
        }
        // the read ended the frame's command list: a new one for what follows
        self.flush();
    }

    /// Node `j`'s image at the finest level no longer than `side` pixels: its size, then r, g, b
    /// of each pixel (scene-linear ACEScg), the top row first. For an add-on's panel.
    pub fn small_picture(&mut self, j: usize, side: u32) -> Option<(u32, u32, Vec<f32>)> {
        self.graph.get(j)?;
        let (w, h) = self.graph.size(j, &self.sources);
        let mut level = 0;
        while (w.max(h) >> level) > side.max(1) && level < 12 {
            level += 1;
        }
        let size = level_size(w, h, level);
        if w <= 1 && h <= 1 {
            return None;
        }
        let mut px = vec![0f32; size.0 as usize * size.1 as usize * 4];
        self.begin_frame();
        self.ofx_read_input(j, level, size, &mut px);
        let rows = px.chunks_exact(size.0 as usize * 4).rev();
        Some((size.0, size.1, rows.flat_map(|r| r.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]])).collect()))
    }

    /// Destroys, now and then, the plug-in instances of nodes no longer in the graph.
    fn ofx_forget_deleted(&mut self) {
        let due = self.ofx_retained.is_none_or(|t| t.elapsed() > std::time::Duration::from_secs(5));
        if !due {
            return;
        }
        self.ofx_retained = Some(std::time::Instant::now());
        let mut live = std::collections::HashSet::new();
        let mut uids = std::collections::HashSet::new();
        for id in self.graph.ids() {
            if let Some(nd) = self.graph.get(id) {
                uids.insert(nd.uid);
                if let NodeKind::Ofx(op) | NodeKind::Addon(op) = &nd.kind {
                    for ctx in [op.context.as_str(), "Filter", "General", "Generator"] {
                        live.insert(Self::ofx_instance(nd, op, ctx));
                    }
                }
            }
        }
        self.ofx_frames.retain(|(u, _), _| uids.contains(u));
        self.ofx_failed.retain(|(u, _), _| uids.contains(u));
        adam_ofx::client::retain_instances(&live);
    }

    /// The reason OFX node `n` passes its input through, if it does (its last render failed).
    pub fn ofx_error(&self, n: usize) -> Option<&str> {
        self.ofx_errors.get(&n).map(String::as_str)
    }

    /// The OFX nodes feeding `n`, itself included (enabled, as the render sees them), whose last
    /// render failed, and why: the image of `n` lacks their effect. A farm render stops on them.
    pub fn ofx_errors_upstream(&self, n: usize) -> Vec<(usize, String)> {
        let mut out = Vec::new();
        if self.ofx_errors.is_empty() {
            return out;
        }
        let mut seen = std::collections::HashSet::new();
        let mut stack = vec![n];
        while let Some(i) = stack.pop() {
            if !seen.insert(i) {
                continue;
            }
            let Some(node) = self.graph.get(i) else { continue };
            if node.disabled {
                stack.extend(node.inputs.get(node.kind.passthrough_input()).copied().flatten());
                continue;
            }
            if let (NodeKind::Ofx(_) | NodeKind::Addon(_), Some(e)) = (&node.kind, self.ofx_errors.get(&i)) {
                out.push((i, e.clone()));
            }
            stack.extend(node.inputs.iter().flatten().copied());
        }
        out.sort();
        out
    }
}

/// The plug-in's output (RGBA floats, rows bottom to top) as half tiles.
fn ofx_tiles(px: &[f32], w: u32, h: u32) -> TiledData {
    use rayon::prelude::*;
    let (tiles_x, tiles_y) = tile_grid(w, h);
    let slot = SLOT_U32 as usize;
    let mut data = vec![0u32; (tiles_x * tiles_y) as usize * slot];
    let t = TILE as usize;
    let (w, h) = (w as usize, h as usize);
    let hb = |v: f32| half::f16::from_f32(v).to_bits() as u32;
    data.par_chunks_mut(slot).enumerate().for_each(|(i, tile)| {
        let (x0, y0) = ((i % tiles_x as usize) * t, (i / tiles_x as usize) * t);
        for py in 0..t.min(h.saturating_sub(y0)) {
            let row = h - 1 - (y0 + py);
            for qx in 0..t.min(w.saturating_sub(x0)) {
                let s = (row * w + x0 + qx) * 4;
                let o = (py * t + qx) * 2;
                tile[o] = hb(px[s]) | (hb(px[s + 1]) << 16);
                tile[o + 1] = hb(px[s + 2]) | (hb(px[s + 3]) << 16);
            }
        }
    });
    TiledData { tiles_x, tiles_y, words_per_tile: slot, data }
}

#[cfg(test)]
mod tests {
    use crate::{Graph, NodeKind};

    /// An OFX node goes through a scene file and comes back the same; a scene of an older
    /// build (no OFX node) still reads, and so does a node of the first OFX build (no context,
    /// no inputs).
    #[test]
    fn ofx_node_round_trips() {
        let mut g = Graph::default();
        let c = g.add("Constant1", NodeKind::Constant(Default::default()), vec![], [0.0, 0.0]);
        let mut p = super::OfxParams { plugin: "com.example.gain".into(), version: [1, 2], label: "Gain".into(), ..Default::default() };
        p.values.insert("gain".into(), super::OfxValue::Number(vec![2.0]));
        p.values.insert("on".into(), super::OfxValue::Bool(true));
        p.values.insert("label".into(), super::OfxValue::Text("x".into()));
        let o = g.add("Gain1", NodeKind::Ofx(Box::new(p.clone())), vec![Some(c)], [0.0, 100.0]);
        let text = g.to_ron_string();
        assert!(!text.contains("context") && !text.contains("inputs: ["), "nothing new written for a node without them");
        let back = Graph::from_ron_str(&text).expect("reads");
        assert_eq!(back.get(o).map(|n| &n.kind), Some(&NodeKind::Ofx(Box::new(p.clone()))));
        // with a context and its clips
        let mut q = p.clone();
        q.context = "General".into();
        q.inputs = vec!["Source".into(), "Other".into(), "Mask".into()];
        let mut g2 = Graph::default();
        let o2 = g2.add("Blend1", NodeKind::Ofx(Box::new(q.clone())), vec![], [0.0, 0.0]);
        let back = Graph::from_ron_str(&g2.to_ron_string()).expect("reads");
        assert_eq!(back.get(o2).map(|n| &n.kind), Some(&NodeKind::Ofx(Box::new(q.clone()))));
        assert_eq!(NodeKind::Ofx(Box::new(q)).input_names(), &["", "other", "mask"]);
        assert_eq!(NodeKind::Ofx(Box::new(p)).input_names(), &[""]);
    }

    /// A number of an OFX node is a path the animation reaches.
    #[test]
    fn ofx_values_animate() {
        let mut g = Graph::default();
        let mut p = super::OfxParams { plugin: "com.example.gain".into(), ..Default::default() };
        p.values.insert("a/b".into(), super::OfxValue::Number(vec![1.0, 2.0]));
        let o = g.add("Gain1", NodeKind::Ofx(Box::new(p)), vec![], [0.0, 0.0]);
        let path = super::anim_path(&g.get(o).unwrap().kind, "a/b", 1);
        assert_eq!(path, "/kind/Ofx/values/a~1b/Number/1");
        let v = crate::anim::node_value(g.get(o).unwrap());
        assert_eq!(crate::anim::get_path(&v, &path), Some(2.0));
        let n = g.get_mut(o).unwrap();
        let mut c = crate::Curve::default();
        c.set_key(1.0, 5.0);
        c.set_key(11.0, 15.0);
        c.keys.iter_mut().for_each(|k| k.interp = crate::Interp::Linear);
        n.anim.insert(path, c);
        g.apply_anim(6.0);
        match &g.get(o).unwrap().kind {
            NodeKind::Ofx(p) => assert_eq!(p.values.get("a/b"), Some(&super::OfxValue::Number(vec![1.0, 10.0]))),
            _ => unreachable!(),
        }
    }

    /// An add-on's node is its own kind in a scene, and its numbers animate under it.
    #[test]
    fn an_add_ons_node_is_its_own_kind() {
        let mut p = super::OfxParams { plugin: "gear.tone-curve/curve".into(), version: [0, 1], label: "Tone Curve".into(), ..Default::default() };
        p.values.insert("mix".into(), super::OfxValue::Number(vec![0.5]));
        p.values.insert("mode".into(), super::OfxValue::Text("soft".into()));
        let mut g = Graph::default();
        let o = g.add("ToneCurve1", NodeKind::Addon(Box::new(p.clone())), vec![], [0.0, 0.0]);
        let text = g.to_ron_string();
        assert!(text.contains("Addon(") && !text.contains("Ofx("), "{text}");
        let back = Graph::from_ron_str(&text).expect("reads");
        assert_eq!(back.get(o).map(|n| &n.kind), Some(&NodeKind::Addon(Box::new(p.clone()))));
        let path = super::anim_path(&g.get(o).unwrap().kind, "mix", 0);
        assert_eq!(path, "/kind/Addon/values/mix/Number/0");
        assert_eq!(crate::anim::get_path(&crate::anim::node_value(g.get(o).unwrap()), &path), Some(0.5));
        // the same settings, and yet not the same node: one cannot be pasted onto the other
        let (a, b) = (NodeKind::Addon(Box::new(p.clone())), NodeKind::Ofx(Box::new(p)));
        assert!(crate::values_fit(&a, &a) && !crate::values_fit(&a, &b));
    }

    /// The output's rows go up from the bottom; the tiles' go down.
    #[test]
    fn output_rows_flipped_into_tiles() {
        let (w, h) = (3u32, 2u32);
        // row 0 (bottom) red 1, row 1 (top) red 2
        let mut px = vec![0f32; (w * h * 4) as usize];
        for x in 0..w as usize {
            px[x * 4] = 1.0;
            px[(w as usize + x) * 4] = 2.0;
        }
        let t = super::ofx_tiles(&px, w, h);
        let d = t.tile(adam_core::TileCoord { tx: 0, ty: 0 });
        let red = |i: usize| half::f16::from_bits(d[i * 2] as u16).to_f32();
        assert_eq!(red(0), 2.0, "the top row first");
        assert_eq!(red(adam_core::TILE as usize), 1.0);
    }
}
