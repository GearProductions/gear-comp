//! Several scenes open at once, one tab each above the graph and the viewer.
//!
//! The window works on one scene at a time: the active one lives in `App` (its graph in the
//! engine, its history, its view of the graph and of the viewer, the edit state of its nodes'
//! tools). Each other open scene keeps the same things in a `SceneState`; switching tabs swaps
//! the two sets (`App::swap_scene`), so every part of the window keeps working on "the scene"
//! as before. The engine's sources and tile cache are shared: a scene switched back to finds its
//! images still decoded.
//!
//! Keys (`handle_scene_keys`, actions of the shortcut table, so the Settings can change them):
//! Ctrl+T or Ctrl+PageDown go to the next scene, going round, Ctrl+PageUp to the previous
//! one (Ctrl+Shift+] / [ are the script editor's indent keys), Ctrl+W closes the current one (the save question first),
//! Ctrl+Shift+N starts a new Gear Comp session with an empty scene, Ctrl+Alt+` /
//! Ctrl+Alt+Shift+` move the keyboard to the next / previous panel. None of them fires while a
//! text field has the keyboard. Space held
//! over a panel opens its right-click menu (`SpaceHold`).
//!
//! Each scene keeps its own backup (backup.rs, `path_for_slot`): untitled scenes beyond the first
//! are told apart by their tab's number. The agent tools act on the active scene unless their
//! `scene` argument names another open one (`App::stored_call`).

use crate::i18n::{fill, t};
use crate::App;
use eframe::egui;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Seconds Space is held over a panel before its right-click menu opens. Short, since a tap of
/// Space (play / pause) is passed on at its release: a tap is shorter than this.
pub const HOLD_SECS: f64 = 0.25;

/// Undo steps kept per scene (as `App::catch_up_snapshot`).
pub const MAX_UNDO: usize = 300;

/// What an open scene keeps of its own while another one is active: everything the window
/// holds about "the scene" (see `App::swap_scene`, which lists the same fields).
pub struct SceneState {
    pub graph: adam_engine::Graph,
    pub scene_session: u64,
    pub graph_path: Option<PathBuf>,
    pub import_save_as: Option<PathBuf>,
    pub undo: Vec<String>,
    pub redo: Vec<String>,
    pub snapshot: String,
    pub saved_snapshot: String,
    pub backup: crate::backup::Timer,
    // the graph's view and selection
    pub pan: egui::Vec2,
    pub zoom: f32,
    pub selected: Option<usize>,
    pub selection: HashSet<usize>,
    pub viewed: Option<usize>,
    pub notes: crate::notes_ui::NotesEdit,
    // the viewer
    pub view_x: f32,
    pub view_y: f32,
    pub scale: f32,
    pub exposure: f32,
    pub layer: String,
    pub channel: u32,
    pub fit_pending: bool,
    pub had_image: bool,
    pub view3d: Option<crate::geo3d_ui::View3d>,
    pub compare: crate::compare::Compare,
    pub region: crate::region::Region,
    pub annot: crate::annot_ui::AnnotEdit,
    pub marquee: Option<(Vec<[f32; 2]>, u8)>,
    // the nodes' tools in the viewer and their panels
    pub roto: crate::roto_ui::RotoEdit,
    pub ramp: crate::ramp_ui::RampEdit,
    pub vignette: crate::vignette_ui::VignetteEdit,
    pub geo: crate::geo_ui::GeoEdit,
    pub gridwarp: crate::gridwarp_ui::GridWarpEdit,
    pub cornerpin: crate::cornerpin_ui::CornerPinEdit,
    pub planar: crate::planar_ui::PlanarEdit,
    pub camtrack: crate::camtrack_ui::CamTrackEdit,
    pub tracker: crate::tracker_ui::TrackerEdit,
    pub flare: crate::flare_ui::FlareEdit,
    pub curves: crate::curves_ui::CurveEditor,
    pub geo3d: crate::geo3d_ui::Geo3dEdit,
    // what the window found out about the scene's nodes
    pub changed_reads: HashSet<usize>,
    pub write_folders: HashMap<usize, (String, std::time::Instant, Vec<adam_engine::Issue>)>,
    pub data_inputs: HashMap<usize, Option<usize>>,
    pub thumbs: crate::thumbs::Thumbs,
}

impl SceneState {
    /// A new empty scene at `fps`: nothing to save, nothing to back up.
    pub fn empty(fps: f32) -> SceneState {
        let mut graph = adam_engine::Graph::default();
        graph.fps = fps;
        let snapshot = graph.to_ron_string();
        SceneState {
            graph,
            scene_session: 0,
            graph_path: None,
            import_save_as: None,
            undo: Vec::new(),
            redo: Vec::new(),
            saved_snapshot: snapshot.clone(),
            backup: crate::backup::Timer::new(&snapshot),
            snapshot,
            pan: egui::vec2(20.0, 20.0),
            zoom: 1.0,
            selected: None,
            selection: HashSet::new(),
            viewed: None,
            notes: Default::default(),
            view_x: 0.0,
            view_y: 0.0,
            scale: 1.0,
            exposure: 0.0,
            layer: adam_engine::RGBA.to_string(),
            channel: 0,
            fit_pending: true,
            had_image: false,
            view3d: None,
            compare: Default::default(),
            region: Default::default(),
            annot: Default::default(),
            marquee: None,
            roto: Default::default(),
            ramp: Default::default(),
            vignette: Default::default(),
            geo: Default::default(),
            gridwarp: Default::default(),
            cornerpin: Default::default(),
            planar: Default::default(),
            camtrack: Default::default(),
            tracker: Default::default(),
            flare: Default::default(),
            curves: Default::default(),
            geo3d: Default::default(),
            changed_reads: HashSet::new(),
            write_folders: HashMap::new(),
            data_inputs: HashMap::new(),
            thumbs: crate::thumbs::Thumbs::new(true),
        }
    }

    pub fn modified(&self) -> bool {
        self.snapshot != self.saved_snapshot
    }

    /// The scene's history brought up to its graph: a step when it changed (an agent's tool on
    /// this scene while another one is active). True when it did.
    pub fn catch_up(&mut self) -> bool {
        self.graph.sync_links();
        let now = self.graph.to_ron_string();
        push_history(&mut self.undo, &mut self.redo, &mut self.snapshot, now)
    }
}

/// The history step for a scene now reading `now`: the previous text onto the undo list (at most
/// MAX_UNDO kept), the redo list emptied. Nothing when it reads the same; an empty `snapshot`
/// (none taken yet) just takes `now`. True when a step was added.
pub fn push_history(undo: &mut Vec<String>, redo: &mut Vec<String>, snapshot: &mut String, now: String) -> bool {
    if now == *snapshot {
        return false;
    }
    if snapshot.is_empty() {
        *snapshot = now;
        return false;
    }
    undo.push(std::mem::replace(snapshot, now));
    if undo.len() > MAX_UNDO {
        undo.remove(0);
    }
    redo.clear();
    true
}

/// One tab: a number of its own for the session (its backup's name, its widgets), and its
/// scene's state while it is not the active one (None for the active one, held by `App`).
pub struct TabEntry {
    pub id: u32,
    pub state: Option<Box<SceneState>>,
}

/// The open scenes, in tab order, and the one the window shows.
pub struct SceneTabs {
    pub tabs: Vec<TabEntry>,
    pub active: usize,
    next_id: u32,
    /// The scene about to be opened goes into a new tab (set by `App::ask`, taken by
    /// `App::make_room`).
    pub open_in_new: bool,
    /// Quitting: the scenes whose changes the user gave up at the question (by tab id).
    pub quit_skip: HashSet<u32>,
    /// Scenes an agent changed while they were not active, already copied before its changes.
    pub agent_copied: HashSet<u32>,
    /// Space held over a panel (its right-click menu).
    pub space: SpaceHold,
    /// The pointer to move into a panel on the next frame (next / previous pane), and the panel
    /// to ring meanwhile (its rectangle, when the ring started).
    pub pane_jump: Option<egui::Pos2>,
    pub pane_ring: Option<(egui::Rect, f64)>,
}

impl Default for SceneTabs {
    fn default() -> Self {
        SceneTabs { tabs: vec![TabEntry { id: 0, state: None }], active: 0, next_id: 1, open_in_new: false, quit_skip: HashSet::new(), agent_copied: HashSet::new(), space: SpaceHold::default(), pane_jump: None, pane_ring: None }
    }
}

impl SceneTabs {
    pub fn len(&self) -> usize {
        self.tabs.len()
    }

    /// The active tab's number (its backup's slot).
    pub fn active_id(&self) -> u32 {
        self.tabs[self.active].id
    }

    /// A new tab holding `state` (the scene being left), right after the active one; returns its
    /// index. The caller makes it active once the window holds the new scene.
    pub fn insert_after_active(&mut self) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        let at = self.active + 1;
        self.tabs.insert(at, TabEntry { id, state: None });
        at
    }

    /// The tab shown once the tab `k` closes: the one after it, else the one before.
    pub fn after_close(&self, k: usize) -> usize {
        if k + 1 < self.tabs.len() {
            k + 1
        } else {
            k.saturating_sub(1)
        }
    }
}

/// The tab `dir` steps away from `cur` among `n`, going round.
pub fn cycle(n: usize, cur: usize, dir: i32) -> usize {
    if n == 0 {
        return 0;
    }
    (cur as i64 + dir as i64).rem_euclid(n as i64) as usize
}

/// Whether a scene being opened or created goes into a new tab: the preference is on and the
/// current scene has a file or changes (an empty untitled scene is simply replaced).
pub fn wants_new_tab(pref: bool, has_file: bool, modified: bool) -> bool {
    pref && (has_file || modified)
}

/// The names the tabs show: each scene's file name (or "Untitled"), the same name twice told
/// apart by a number.
pub fn display_names(names: &[String]) -> Vec<String> {
    let mut seen: HashMap<&str, usize> = HashMap::new();
    names
        .iter()
        .map(|n| {
            let k = seen.entry(n.as_str()).or_insert(0);
            *k += 1;
            if *k == 1 {
                n.clone()
            } else {
                format!("{n} ({k})")
            }
        })
        .collect()
}

/// One open scene as the tabs and the agents see it.
#[derive(Clone, Debug)]
pub struct SceneEntry {
    pub name: String,
    pub path: Option<PathBuf>,
    pub modified: bool,
}

/// The open scene an agent's `scene` argument names among `scenes`: its index (an integer), its
/// name as listed (any case), its file name or stem, or its full path. None when none matches.
pub fn find_scene(query: &serde_json::Value, scenes: &[SceneEntry]) -> Option<usize> {
    if let Some(i) = query.as_u64() {
        return ((i as usize) < scenes.len()).then_some(i as usize);
    }
    let q = query.as_str()?.trim();
    if q.is_empty() {
        return None;
    }
    if let Ok(i) = q.parse::<usize>() {
        if i < scenes.len() {
            return Some(i);
        }
    }
    let low = q.to_lowercase();
    let by = |f: &dyn Fn(&SceneEntry) -> bool| scenes.iter().position(f);
    by(&|s| s.name.to_lowercase() == low)
        .or_else(|| by(&|s| s.path.as_ref().is_some_and(|p| adam_engine::paths::same(&p.to_string_lossy(), q))))
        .or_else(|| by(&|s| s.path.as_ref().and_then(|p| p.file_name()).is_some_and(|f| f.to_string_lossy().to_lowercase() == low)))
        .or_else(|| by(&|s| s.path.as_ref().and_then(|p| p.file_stem()).is_some_and(|f| f.to_string_lossy().to_lowercase() == low)))
}

/// The open scenes as the `scene_tabs` tool lists them.
pub fn scenes_json(scenes: &[SceneEntry], active: usize) -> serde_json::Value {
    let list: Vec<serde_json::Value> = scenes
        .iter()
        .enumerate()
        .map(|(i, s)| serde_json::json!({"index": i, "name": s.name, "path": s.path, "modified": s.modified, "active": i == active}))
        .collect();
    serde_json::json!({"scenes": list, "active": active})
}

use crate::shortcuts::Act;

/// The actions of this module's keys.
pub const SCENE_ACTS: [Act; 6] = [Act::NextScene, Act::PrevScene, Act::CloseScene, Act::NewSession, Act::NextPanel, Act::PrevPanel];

/// The first scene action whose key was pressed this frame, the key taken out of the frame's
/// events (so that a brush's [ / ] or a panel's own keys do not see it too).
pub fn take_scene_key(i: &mut egui::InputState) -> Option<Act> {
    let fired = |e: &egui::Event| match e {
        egui::Event::Key { key, physical_key, pressed: true, modifiers, .. } => SCENE_ACTS.into_iter().find(|a| crate::shortcuts::event_fires(*a, *key, *physical_key, *modifiers)),
        _ => None,
    };
    let pos = i.events.iter().position(|e| fired(e).is_some())?;
    fired(&i.events.remove(pos))
}

/// The panel `dir` steps away from the one under `pointer` among `panes` (in their order), going
/// round; from outside them, the first (or the last going back).
pub fn next_pane(panes: &[egui::Rect], pointer: Option<egui::Pos2>, dir: i32) -> Option<usize> {
    if panes.is_empty() {
        return None;
    }
    let cur = pointer.and_then(|p| panes.iter().position(|r| r.contains(p)));
    Some(match cur {
        Some(c) => cycle(panes.len(), c, dir),
        None if dir < 0 => panes.len() - 1,
        None => 0,
    })
}

/// Space (the key of `Act::PanelMenu`) held over a panel opens its right-click menu, as a right
/// click there would. A Space pressed and released sooner is passed on as it was (play /
/// pause…), at its release; while a text field has the keyboard, Space is left alone.
#[derive(Default)]
pub struct SpaceHold {
    /// When Space went down (seconds), while it is held.
    down_at: Option<f64>,
    /// The menu opened for this press: its release is not passed on.
    fired: bool,
    /// The right button pressed for the menu, released on the next frame at this place.
    release_at: Option<egui::Pos2>,
}

impl SpaceHold {
    /// Rewrites the frame's `events` at `now`; `typing`: a text field has the keyboard; `pointer`:
    /// where the mouse is. Returns true while the next frames are needed (Space held, a release
    /// to send).
    /// `hold`: the key held (None: no bare key is set, every event passes).
    pub fn filter(&mut self, events: &mut Vec<egui::Event>, now: f64, typing: bool, pointer: Option<egui::Pos2>, hold: Option<egui::Key>) -> bool {
        use egui::{Event, PointerButton};
        let Some(hold) = hold else {
            self.down_at = None;
            self.fired = false;
            if let Some(p) = self.release_at.take() {
                events.insert(0, Event::PointerButton { pos: p, button: PointerButton::Secondary, pressed: false, modifiers: egui::Modifiers::NONE });
            }
            return false;
        };
        let mut out = Vec::with_capacity(events.len() + 2);
        if let Some(p) = self.release_at.take() {
            out.push(Event::PointerButton { pos: p, button: PointerButton::Secondary, pressed: false, modifiers: egui::Modifiers::NONE });
        }
        for e in events.drain(..) {
            match &e {
                Event::Key { key, pressed: true, modifiers, .. } if *key == hold && modifiers.is_none() && (self.down_at.is_some() || !typing) => {
                    // held: the key's repeats are swallowed too
                    if self.down_at.is_none() {
                        self.down_at = Some(now);
                        self.fired = false;
                    }
                    continue;
                }
                Event::Key { key, pressed: false, physical_key, .. } if *key == hold && self.down_at.is_some() => {
                    self.down_at = None;
                    if !std::mem::take(&mut self.fired) {
                        // a tap: the press and its release, as they came
                        out.push(Event::Key { key: hold, physical_key: *physical_key, pressed: true, repeat: false, modifiers: egui::Modifiers::NONE });
                        out.push(e.clone());
                    }
                    continue;
                }
                Event::WindowFocused(false) => {
                    self.down_at = None;
                    self.fired = false;
                }
                _ => {}
            }
            out.push(e);
        }
        if let Some(t0) = self.down_at {
            if !self.fired && now - t0 >= HOLD_SECS {
                self.fired = true;
                if let Some(p) = pointer {
                    out.push(Event::PointerButton { pos: p, button: PointerButton::Secondary, pressed: true, modifiers: egui::Modifiers::NONE });
                    self.release_at = Some(p);
                }
            }
        }
        *events = out;
        self.down_at.is_some() || self.release_at.is_some()
    }
}

/// The command that starts a new Gear Comp session (Ctrl+Shift+N): this program again, with no
/// file (an empty scene), without the variables that make it open a scene or run a test.
pub fn new_session_command(exe: &Path) -> std::process::Command {
    let mut c = std::process::Command::new(exe);
    adam_core::platform::no_console(&mut c);
    for (k, _) in std::env::vars_os() {
        let name = k.to_string_lossy();
        if name.starts_with("GEAR_COMP_TEST") || matches!(name.as_ref(), "GEAR_COMP_OPEN" | "GEAR_COMP_GRAPH" | "GEAR_COMP_VIEW" | "GEAR_COMP_AUTOPLAY") {
            c.env_remove(&k);
        }
    }
    if let Some(dir) = exe.parent() {
        c.current_dir(dir);
    }
    c
}

impl App {
    /// The open scenes, the active one included, in tab order.
    pub(crate) fn scene_entries(&self) -> Vec<SceneEntry> {
        let name_of = |path: &Option<PathBuf>, save_as: &Option<PathBuf>| path.as_ref().or(save_as.as_ref()).and_then(|p| p.file_name()).map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| t("Untitled").to_string());
        let raw: Vec<SceneEntry> = self
            .scenes
            .tabs
            .iter()
            .map(|tab| match &tab.state {
                Some(st) => SceneEntry { name: name_of(&st.graph_path, &st.import_save_as), path: st.graph_path.clone(), modified: st.modified() },
                None => SceneEntry { name: name_of(&self.graph_path, &self.import_save_as), path: self.graph_path.clone(), modified: self.modified() },
            })
            .collect();
        let names = display_names(&raw.iter().map(|e| e.name.clone()).collect::<Vec<_>>());
        raw.into_iter().zip(names).map(|(e, name)| SceneEntry { name, ..e }).collect()
    }

    /// Why the window cannot change scenes now (work that belongs to the scene on screen), or
    /// None.
    pub(crate) fn scene_busy(&self) -> Option<&'static str> {
        #[cfg(feature = "corpo")]
        if self.corpo.active() {
            return Some(t("a studio session is open (leave it first)"));
        }
        if self.opening.is_some() || self.importing.is_some() {
            Some(t("a scene is loading"))
        } else if self.render_run.is_some() {
            Some(t("a render is running in the window"))
        } else if self.track_run.is_some() || self.cam_solve.is_some() {
            Some(t("tracking is running"))
        } else if self.matte.busy() || self.aicrypto.busy() {
            Some(t("a node is computing in the background"))
        } else {
            None
        }
    }

    /// Exchanges the window's scene with `st`: afterwards the window holds the scene that was in
    /// `st`, and `st` the one the window held.
    fn swap_scene(&mut self, st: &mut SceneState) {
        use std::mem::swap;
        swap(&mut self.engine.graph, &mut st.graph);
        swap(&mut self.engine.scene_session, &mut st.scene_session);
        swap(&mut self.graph_path, &mut st.graph_path);
        swap(&mut self.import_save_as, &mut st.import_save_as);
        swap(&mut self.undo, &mut st.undo);
        swap(&mut self.redo, &mut st.redo);
        swap(&mut self.snapshot, &mut st.snapshot);
        swap(&mut self.saved_snapshot, &mut st.saved_snapshot);
        swap(&mut self.backup, &mut st.backup);
        swap(&mut self.graph_ui.pan, &mut st.pan);
        swap(&mut self.graph_ui.zoom, &mut st.zoom);
        swap(&mut self.graph_ui.selected, &mut st.selected);
        swap(&mut self.graph_ui.selection, &mut st.selection);
        swap(&mut self.graph_ui.viewed, &mut st.viewed);
        swap(&mut self.graph_ui.notes, &mut st.notes);
        swap(&mut self.view_x, &mut st.view_x);
        swap(&mut self.view_y, &mut st.view_y);
        swap(&mut self.scale, &mut st.scale);
        swap(&mut self.exposure, &mut st.exposure);
        swap(&mut self.layer, &mut st.layer);
        swap(&mut self.channel, &mut st.channel);
        swap(&mut self.fit_pending, &mut st.fit_pending);
        swap(&mut self.had_image, &mut st.had_image);
        swap(&mut self.view3d, &mut st.view3d);
        swap(&mut self.compare, &mut st.compare);
        swap(&mut self.region, &mut st.region);
        swap(&mut self.annot, &mut st.annot);
        swap(&mut self.marquee, &mut st.marquee);
        swap(&mut self.roto, &mut st.roto);
        swap(&mut self.ramp, &mut st.ramp);
        swap(&mut self.vignette, &mut st.vignette);
        swap(&mut self.geo, &mut st.geo);
        swap(&mut self.gridwarp, &mut st.gridwarp);
        swap(&mut self.cornerpin, &mut st.cornerpin);
        swap(&mut self.planar, &mut st.planar);
        swap(&mut self.camtrack, &mut st.camtrack);
        swap(&mut self.tracker, &mut st.tracker);
        swap(&mut self.flare, &mut st.flare);
        swap(&mut self.curves, &mut st.curves);
        swap(&mut self.geo3d, &mut st.geo3d);
        swap(&mut self.changed_reads, &mut st.changed_reads);
        swap(&mut self.write_folders, &mut st.write_folders);
        swap(&mut self.data_inputs, &mut st.data_inputs);
        // the thumbnails' switch is the window's, their images the scene's
        let shown = self.thumbs.enabled;
        swap(&mut self.thumbs, &mut st.thumbs);
        self.thumbs.enabled = shown;
    }

    /// The window now shows another scene: what the window remembered of the previous one's
    /// nodes (by their number) is let go, the new one's Reads attached to their files.
    fn after_scene_switch(&mut self) {
        self.engine.guide = None;
        self.engine.paint_only = None;
        self.engine.mask_view = None;
        self.engine.scene_name = self.graph_path.as_ref().map(|p| p.to_string_lossy().to_string()).unwrap_or_default();
        self.engine.resolve_reads();
        let f = self.engine.graph.frame;
        self.engine.graph.apply_anim(f as f32);
        crate::anim_ui::invalidate();
        self.timeline.play(0);
        self.tl_pending = None;
        self.last_full = None;
        self.region_frozen = None;
        self.last_shown = None;
        self.cache_viewed = None;
        self.computed_view = None;
        self.pix_at = None;
        self.pix_val = None;
        self.pipette_pick = None;
        self.pipette_drag = None;
        self.pipette_owner = None;
        self.read_path_edit_for = None;
        self.read_path_edit.clear();
        self.crypto_pick = false;
        self.rampp_drag = None;
        self.scripts.scene_replaced();
        self.assistant.scene_edited();
        // an agent's first change in this scene gets its own copy before it
        self.assistant.saved = false;
    }

    /// Shows the open scene `k`. Refused (with the reason) while work of the scene on screen
    /// runs.
    pub(crate) fn activate_scene(&mut self, k: usize) -> Result<(), String> {
        if k >= self.scenes.len() {
            return Err(t("No such scene").to_string());
        }
        if k == self.scenes.active {
            return Ok(());
        }
        if let Some(why) = self.scene_busy() {
            return Err(fill(t("Cannot switch scenes now: {}"), &[&why]));
        }
        // the scene being left: its last changes a step of its history
        self.catch_up_snapshot();
        let Some(mut st) = self.scenes.tabs[k].state.take() else { return Err(t("No such scene").to_string()) };
        self.swap_scene(&mut st);
        let was = self.scenes.active;
        self.scenes.tabs[was].state = Some(st);
        self.scenes.active = k;
        self.after_scene_switch();
        Ok(())
    }

    /// A new tab with an empty scene, made the active one. Refused (with the reason) while work
    /// of the scene on screen runs.
    pub(crate) fn open_new_tab(&mut self) -> Result<(), String> {
        if let Some(why) = self.scene_busy() {
            return Err(fill(t("Cannot switch scenes now: {}"), &[&why]));
        }
        self.catch_up_snapshot();
        let mut st = Box::new(SceneState::empty(self.prefs.default_fps));
        self.swap_scene(&mut st);
        let was = self.scenes.active;
        self.scenes.tabs[was].state = Some(st);
        self.scenes.active = self.scenes.insert_after_active();
        self.engine.new_scene_session();
        self.after_scene_switch();
        Ok(())
    }

    /// The scene about to be opened or created goes into a new tab when `ask` decided so;
    /// otherwise it replaces the current one. False when the new tab could not be made: the
    /// current scene, whose save question was skipped, must then stay as it is.
    pub(crate) fn make_room(&mut self) -> bool {
        if std::mem::take(&mut self.scenes.open_in_new) {
            if let Err(e) = self.open_new_tab() {
                self.message = e;
                return false;
            }
        }
        true
    }

    /// Whether a scene opened or created now goes into a new tab (Settings, and the current
    /// scene has a file or changes).
    pub(crate) fn opens_in_new_tab(&self) -> bool {
        wants_new_tab(self.prefs.open_in_tab, self.graph_path.is_some() || self.import_save_as.is_some(), self.modified()) && self.scene_busy().is_none()
    }

    /// The open scene (another tab) whose file is `p`.
    pub(crate) fn tab_of_path(&self, p: &Path) -> Option<usize> {
        // made absolute: a tab opened from a relative path on the command line is found too
        let abs = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf()).to_string_lossy().into_owned();
        let s = abs(p);
        self.scenes.tabs.iter().position(|tab| tab.state.as_ref().and_then(|st| st.graph_path.as_ref()).is_some_and(|q| adam_engine::paths::same(&abs(q), &s)))
    }

    /// Closes the active scene (its changes saved or given up already): the next tab shows; the
    /// last one gives way to an empty scene.
    pub(crate) fn close_active_scene(&mut self) {
        if self.scenes.len() < 2 {
            self.new_scene();
            return;
        }
        if let Some(why) = self.scene_busy() {
            self.message = fill(t("Cannot switch scenes now: {}"), &[&why]);
            return;
        }
        // its backup goes: it was closed properly
        self.backup_leave();
        let closing = self.scenes.active;
        let next = self.scenes.after_close(closing);
        let Some(mut st) = self.scenes.tabs[next].state.take() else { return };
        self.swap_scene(&mut st);
        drop(st);
        let id = self.scenes.tabs[closing].id;
        self.scenes.agent_copied.remove(&id);
        self.scenes.quit_skip.remove(&id);
        self.scenes.tabs.remove(closing);
        self.scenes.active = if next > closing { next - 1 } else { next };
        self.after_scene_switch();
        self.message = t("Scene closed").into();
    }

    /// The scene `dir` tabs away, going round (Ctrl+T, Ctrl+PageDown / PageUp).
    pub(crate) fn step_scene(&mut self, dir: i32) {
        if self.scenes.len() < 2 {
            self.message = t("Only one scene is open").into();
            return;
        }
        let k = cycle(self.scenes.len(), self.scenes.active, dir);
        if let Err(e) = self.activate_scene(k) {
            self.message = e;
        }
    }

    /// A modified scene not given up yet at the quit question: the active one first.
    pub(crate) fn next_unsaved_scene(&self) -> Option<usize> {
        let skip = |id: u32| self.scenes.quit_skip.contains(&id);
        if self.modified() && !skip(self.scenes.active_id()) {
            return Some(self.scenes.active);
        }
        self.scenes.tabs.iter().position(|tab| tab.state.as_ref().is_some_and(|st| st.modified()) && !skip(tab.id))
    }

    /// The other open scenes with unsaved changes (their names), for the quit question.
    pub(crate) fn other_unsaved_names(&self) -> Vec<String> {
        let entries = self.scene_entries();
        self.scenes
            .tabs
            .iter()
            .enumerate()
            .filter(|(k, tab)| *k != self.scenes.active && tab.state.as_ref().is_some_and(|st| st.modified()) && !self.scenes.quit_skip.contains(&tab.id))
            .map(|(k, _)| entries[k].name.clone())
            .collect()
    }

    /// A new Gear Comp session with an empty scene (Ctrl+Shift+N): a second process, with its own
    /// memory and backups.
    pub(crate) fn new_session(&mut self) {
        let started = std::env::current_exe().map_err(|e| e.to_string()).and_then(|exe| new_session_command(&exe).spawn().map_err(|e| e.to_string()));
        self.message = match started {
            Ok(_) => t("A new Gear Comp session is starting").to_string(),
            Err(e) => fill(t("Cannot start a new session: {}"), &[&e]),
        };
    }

    /// The backups of the scenes in the other tabs, when due (they change through agents), and
    /// at once with `now_all` (the graphics card lost).
    pub(crate) fn backup_tick_stored(&mut self, now: f64, now_all: bool) {
        let rendering = self.render_run.is_some();
        for tab in self.scenes.tabs.iter_mut() {
            let Some(st) = tab.state.as_mut() else { continue };
            if st.graph.ids().next().is_none() {
                continue;
            }
            if !now_all && !st.backup.tick(&st.snapshot, now, rendering) {
                continue;
            }
            if now_all && !st.modified() {
                continue;
            }
            let Ok(text) = st.graph.file_text() else { continue };
            let path = crate::backup::path_for_slot(st.graph_path.as_deref(), tab.id);
            if now_all {
                let _ = crate::backup::write_file(&path, &text);
                continue;
            }
            let writer = std::thread::spawn(move || match crate::backup::write_file(&path, &text) {
                Ok(()) => true,
                Err(e) => {
                    adam_core::session_log::line("backup", &format!("{}: {e}", path.display()));
                    false
                }
            });
            st.backup.writing(writer, &st.snapshot, now);
        }
    }

    /// Quitting properly: the backups of the scenes in the other tabs go too.
    pub(crate) fn backup_leave_stored(&mut self) {
        for tab in self.scenes.tabs.iter_mut() {
            if let Some(st) = tab.state.as_mut() {
                st.backup.finish();
                crate::backup::remove(&crate::backup::path_for_slot(st.graph_path.as_deref(), tab.id));
            }
        }
    }

    /// An agent's tool on the open scene `k`, not the active one: run on its graph (swapped into
    /// the engine for the call), its change a step of that scene's history.
    pub(crate) fn stored_call(engine: &mut adam_engine::Engine, scenes: &mut SceneTabs, k: usize, catalog: &adam_engine::agent::Catalog, name: &str, args: &serde_json::Value, script: bool) -> Result<serde_json::Value, String> {
        let id = scenes.tabs[k].id;
        let st = scenes.tabs[k].state.as_mut().ok_or("no such scene")?;
        if !script && crate::assistant::changes_scene(name) && !scenes.agent_copied.contains(&id) {
            if let Some(p) = &st.graph_path {
                let _ = adam_engine::agent::save_agent_copy(&st.graph, p, "before_agent");
            }
            scenes.agent_copied.insert(id);
        }
        let name_before = std::mem::replace(&mut engine.scene_name, st.graph_path.as_ref().map(|p| p.to_string_lossy().to_string()).unwrap_or_default());
        std::mem::swap(&mut engine.graph, &mut st.graph);
        std::mem::swap(&mut engine.scene_session, &mut st.scene_session);
        let mut r = adam_engine::agent::call(engine, catalog, name, args);
        std::mem::swap(&mut engine.graph, &mut st.graph);
        std::mem::swap(&mut engine.scene_session, &mut st.scene_session);
        engine.scene_name = name_before;
        if name == "scene_overview" {
            if let Ok(v) = &mut r {
                let mut sel: Vec<usize> = st.selection.iter().copied().collect();
                sel.sort_unstable();
                v["selected"] = serde_json::json!(sel);
                v["active"] = serde_json::json!(st.selected);
            }
        }
        st.catch_up();
        r
    }

    /// The scene keys (see the module's text). Not while a text field has the keyboard or a
    /// question is open.
    pub(crate) fn handle_scene_keys(&mut self, ctx: &egui::Context) {
        if crate::graph_ui::text_field_focused(ctx) || self.dialogs.confirm.is_some() {
            return;
        }
        let Some(k) = ctx.input_mut(take_scene_key) else { return };
        match k {
            Act::NextScene => self.step_scene(1),
            Act::PrevScene => self.step_scene(-1),
            Act::CloseScene => self.ask(crate::menus::Pending::CloseScene, ctx),
            Act::NewSession => self.new_session(),
            Act::NextPanel => self.jump_pane(ctx, 1),
            Act::PrevPanel => self.jump_pane(ctx, -1),
            _ => {}
        }
    }

    /// The panels of the main window, in order across it (left to right, then top to bottom):
    /// the shown tab of each group and where its content is.
    fn panes(&self) -> Vec<(crate::Tab, egui::Rect)> {
        let mut v: Vec<(crate::Tab, egui::Rect)> = self
            .dock
            .iter_leaves()
            .filter_map(|(_, leaf)| leaf.tabs.get(leaf.active.0).map(|t| (*t, leaf.viewport)))
            .filter(|(_, r)| r.is_positive() && r.width() > 4.0 && r.height() > 4.0)
            .collect();
        v.sort_by(|a, b| (a.1.left().round(), a.1.top().round()).partial_cmp(&(b.1.left().round(), b.1.top().round())).unwrap_or(std::cmp::Ordering::Equal));
        v
    }

    /// Moves the keyboard to the next (`dir` 1) or previous (-1) panel: the window's keys go to
    /// the panel under the pointer, so the pointer moves to the middle of that panel, which is
    /// ringed a moment.
    pub(crate) fn jump_pane(&mut self, ctx: &egui::Context, dir: i32) {
        let panes = self.panes();
        let rects: Vec<egui::Rect> = panes.iter().map(|(_, r)| *r).collect();
        let Some(k) = next_pane(&rects, ctx.input(|i| i.pointer.latest_pos()), dir) else { return };
        let (tab, r) = panes[k];
        let at = r.center();
        ctx.send_viewport_cmd(egui::ViewportCommand::CursorPosition(at));
        self.scenes.pane_jump = Some(at);
        self.scenes.pane_ring = Some((r, ctx.input(|i| i.time)));
        self.message = fill(t("Keyboard in: {}"), &[&tab.label()]);
    }

    /// The ring around the panel the keyboard just moved to, fading out.
    pub(crate) fn paint_pane_ring(&mut self, ctx: &egui::Context) {
        let Some((r, t0)) = self.scenes.pane_ring else { return };
        let age = ctx.input(|i| i.time) - t0;
        if age > 0.8 {
            self.scenes.pane_ring = None;
            return;
        }
        let a = (1.0 - age / 0.8).clamp(0.0, 1.0) as f32;
        let col = crate::gear_theme::look().pal.accent.gamma_multiply(a);
        let p = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("pane_ring")));
        p.rect_stroke(r.shrink(1.0), 6.0, egui::Stroke::new(2.0, col), egui::StrokeKind::Inside);
        ctx.request_repaint();
    }

    /// Before the frame: Space held over a panel (its right-click menu), the pointer moved into
    /// the panel the keyboard went to.
    pub(crate) fn scene_raw_input(&mut self, ctx: &egui::Context, raw: &mut egui::RawInput) {
        if let Some(p) = self.scenes.pane_jump.take() {
            raw.events.push(egui::Event::PointerMoved(p));
        }
        let now = raw.time.unwrap_or_else(|| ctx.input(|i| i.time));
        let typing = crate::graph_ui::text_field_focused(ctx);
        let pointer = ctx.input(|i| i.pointer.latest_pos());
        let hold = crate::shortcuts::held_key(Act::PanelMenu);
        if self.scenes.space.filter(&mut raw.events, now, typing, pointer, hold) {
            ctx.request_repaint_after(std::time::Duration::from_millis(40));
        }
    }

    /// The tabs of the open scenes, above the panels (only with two scenes or more): a click
    /// shows one, its cross or a middle click closes it, its right click offers the rest; + opens
    /// a new empty scene.
    pub(crate) fn scene_tab_strip(&mut self, root: &mut egui::Ui) {
        if self.scenes.len() < 2 {
            return;
        }
        let look = crate::gear_theme::look();
        let pal = look.pal;
        let entries = self.scene_entries();
        let active = self.scenes.active;
        let frame = egui::Frame::NONE.fill(pal.ground).inner_margin(egui::Margin { left: look.edge as i8, right: look.edge as i8, top: look.gap.min(6.0) as i8, bottom: 0 });
        enum Do {
            Show(usize),
            Close(usize),
            CloseOthers(usize),
            New,
        }
        let mut act: Option<Do> = None;
        egui::Panel::top("scene_tabs").frame(frame).exact_size(28.0 + look.gap.min(6.0)).resizable(false).show_separator_line(false).show(root, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                for (k, e) in entries.iter().enumerate() {
                    let on = k == active;
                    let font = egui::FontId::proportional(13.0);
                    let ink = if on { pal.ink } else { pal.ink_muted };
                    let galley = ui.painter().layout_no_wrap(e.name.clone(), font, ink);
                    let w = (12.0 + galley.size().x + 8.0 + 18.0 + 6.0).min(260.0);
                    let (rect, r) = ui.allocate_exact_size(egui::vec2(w, 28.0), egui::Sense::click());
                    let close_r = egui::Rect::from_center_size(egui::pos2(rect.right() - 14.0, rect.center().y), egui::vec2(18.0, 18.0));
                    let over_close = r.hover_pos().is_some_and(|p| close_r.contains(p));
                    let fill_c = if on { pal.surface } else if r.hovered() { pal.raised } else { pal.sunken };
                    let p = ui.painter();
                    p.rect_filled(rect, egui::CornerRadius { nw: 8, ne: 8, sw: 0, se: 0 }, fill_c);
                    if on {
                        p.rect_filled(egui::Rect::from_min_max(egui::pos2(rect.left() + 6.0, rect.bottom() - 2.0), egui::pos2(rect.right() - 6.0, rect.bottom())), 1.0, pal.accent);
                    }
                    let text_clip = egui::Rect::from_min_max(rect.min, egui::pos2(close_r.left() - 4.0, rect.max.y));
                    p.with_clip_rect(text_clip).galley(egui::pos2(rect.left() + 12.0, rect.center().y - galley.size().y * 0.5), galley, ink);
                    // a dot for unsaved changes, the cross under the pointer (or on the active tab)
                    if over_close || (on && !e.modified) || (r.hovered() && !e.modified) {
                        let col = if over_close { pal.ink } else { pal.ink_muted };
                        crate::icons::paint(p, close_r.shrink(4.0), "fermer", col, col);
                    } else if e.modified {
                        p.circle_filled(close_r.center(), 3.5, if on { pal.accent } else { pal.ink_muted });
                    }
                    crate::guide_ui::mark_response(ui, &e.name, &r);
                    let tip = match &e.path {
                        Some(path) => path.display().to_string(),
                        None => t("Not saved yet").to_string(),
                    };
                    let tip = if e.modified { format!("{tip}\n{}", t("Unsaved changes")) } else { tip };
                    let r = r.on_hover_text(tip);
                    if r.clicked() {
                        act = Some(if over_close { Do::Close(k) } else { Do::Show(k) });
                    }
                    if r.middle_clicked() {
                        act = Some(Do::Close(k));
                    }
                    r.context_menu(|ui| {
                        if crate::guide_ui::button(ui, "Close scene").clicked() {
                            act = Some(Do::Close(k));
                            ui.close();
                        }
                        if crate::guide_ui::button_enabled(ui, entries.len() > 1, "Close other scenes").clicked() {
                            act = Some(Do::CloseOthers(k));
                            ui.close();
                        }
                        if let Some(path) = &e.path {
                            ui.separator();
                            if crate::guide_ui::button(ui, "Copy the file's path").clicked() {
                                ui.ctx().copy_text(path.display().to_string());
                                ui.close();
                            }
                            if crate::guide_ui::button(ui, "Show in its folder").clicked() {
                                if let Some(dir) = path.parent() {
                                    adam_core::platform::open_path(dir);
                                }
                                ui.close();
                            }
                        }
                    });
                }
                let (rect, r) = ui.allocate_exact_size(egui::vec2(28.0, 28.0), egui::Sense::click());
                let fill_c = if r.hovered() { pal.raised } else { pal.ground };
                ui.painter().rect_filled(rect.shrink(2.0), 8.0, fill_c);
                ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, "+", egui::FontId::proportional(18.0), pal.ink_muted);
                crate::guide_ui::mark_response(ui, "New scene tab", &r);
                if r.on_hover_text(t("New scene in a new tab")).clicked() {
                    act = Some(Do::New);
                }
            });
        });
        let ctx = root.ctx().clone();
        match act {
            Some(Do::Show(k)) => {
                if let Err(e) = self.activate_scene(k) {
                    self.message = e;
                }
            }
            Some(Do::Close(k)) => match self.activate_scene(k) {
                Ok(()) => self.ask(crate::menus::Pending::CloseScene, &ctx),
                Err(e) => self.message = e,
            },
            Some(Do::CloseOthers(k)) => {
                // one at a time from the end, each with its own save question when it has changes
                self.close_others = Some((self.scenes.tabs[k].id, None));
            }
            Some(Do::New) => {
                if let Err(e) = self.open_new_tab() {
                    self.message = e;
                } else {
                    self.message = t("New scene").into();
                }
            }
            None => {}
        }
    }

    /// "Close other scenes": the next other scene closed (the save question when it has
    /// changes), until only the kept one is left. A question cancelled (its scene still open)
    /// ends the round.
    pub(crate) fn close_others_step(&mut self, ctx: &egui::Context) {
        let Some((keep, asked)) = self.close_others else { return };
        if self.dialogs.confirm.is_some() || self.opening.is_some() {
            return;
        }
        if asked.is_some_and(|a| self.scenes.tabs.iter().any(|tab| tab.id == a)) {
            self.close_others = None;
            return;
        }
        let Some(k) = self.scenes.tabs.iter().rposition(|tab| tab.id != keep) else {
            self.close_others = None;
            return;
        };
        match self.activate_scene(k) {
            Ok(()) => {
                self.close_others = Some((keep, Some(self.scenes.tabs[k].id)));
                self.ask(crate::menus::Pending::CloseScene, ctx);
            }
            Err(e) => {
                self.message = e;
                self.close_others = None;
            }
        }
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Key, Modifiers};

    #[test]
    fn tabs_go_round() {
        assert_eq!(cycle(3, 2, 1), 0);
        assert_eq!(cycle(3, 0, -1), 2);
        assert_eq!(cycle(3, 1, 1), 2);
        assert_eq!(cycle(1, 0, 1), 0);
        assert_eq!(cycle(0, 0, 1), 0);
    }

    #[test]
    fn a_new_tab_goes_after_the_active_one_and_closing_shows_the_next() {
        let mut s = SceneTabs::default();
        assert_eq!((s.len(), s.active_id()), (1, 0));
        let k = s.insert_after_active();
        assert_eq!(k, 1);
        s.active = 0;
        let k2 = s.insert_after_active();
        assert_eq!(k2, 1, "inserted right after the active tab");
        let ids: Vec<u32> = s.tabs.iter().map(|t| t.id).collect();
        assert_eq!(ids, vec![0, 2, 1], "each tab keeps its own number");
        assert_eq!(s.after_close(0), 1);
        assert_eq!(s.after_close(2), 1, "the last tab closed: the one before it");
    }

    #[test]
    fn only_a_scene_with_a_file_or_changes_gives_way_to_a_new_tab() {
        assert!(wants_new_tab(true, true, false));
        assert!(wants_new_tab(true, false, true));
        assert!(!wants_new_tab(true, false, false), "an empty untitled scene is replaced");
        assert!(!wants_new_tab(false, true, true), "the preference says replace");
    }

    #[test]
    fn the_same_name_twice_is_told_apart() {
        let n = display_names(&["Untitled".into(), "shot.adam".into(), "Untitled".into(), "Untitled".into()]);
        assert_eq!(n, vec!["Untitled", "shot.adam", "Untitled (2)", "Untitled (3)"]);
    }

    #[test]
    fn agents_name_a_scene_by_index_name_file_or_path() {
        let s = vec![
            SceneEntry { name: "Untitled".into(), path: None, modified: true },
            SceneEntry { name: "sh010_v002.adam".into(), path: Some(PathBuf::from("D:/shots/sh010_v002.adam")), modified: false },
        ];
        assert_eq!(find_scene(&serde_json::json!(1), &s), Some(1));
        assert_eq!(find_scene(&serde_json::json!("0"), &s), Some(0));
        assert_eq!(find_scene(&serde_json::json!("untitled"), &s), Some(0));
        assert_eq!(find_scene(&serde_json::json!("SH010_v002.adam"), &s), Some(1));
        assert_eq!(find_scene(&serde_json::json!("sh010_v002"), &s), Some(1));
        assert_eq!(find_scene(&serde_json::json!("D:/shots/sh010_v002.adam"), &s), Some(1));
        assert_eq!(find_scene(&serde_json::json!("other"), &s), None);
        let mut both = s.to_vec();
        both.push(SceneEntry { name: "sh010_v002.gcomp".into(), path: Some("D:/shots/sh010_v002.gcomp".into()), modified: false });
        assert_eq!(find_scene(&serde_json::json!("SH010_v002.GCOMP"), &both), Some(2));
        assert_eq!(find_scene(&serde_json::json!("SH010_v002.adam"), &both), Some(1));
        assert_eq!(find_scene(&serde_json::json!(5), &s), None);
        let j = scenes_json(&s, 1);
        assert_eq!(j["active"], 1);
        assert_eq!(j["scenes"][0]["modified"], true);
        assert_eq!(j["scenes"][1]["active"], true);
    }

    #[test]
    fn scene_keys() {
        let key = |key: Key, physical: Option<Key>, modifiers: Modifiers| {
            let raw = egui::RawInput { events: vec![Event::Key { key, physical_key: physical, pressed: true, repeat: false, modifiers }], ..Default::default() };
            let mut i = egui::InputState::default().begin_pass(raw, false, 1.0, Default::default());
            let got = take_scene_key(&mut i);
            assert!(got.is_none() || i.events.is_empty(), "the key is taken out");
            got
        };
        let ctrl = Modifiers::COMMAND;
        let cs = Modifiers { shift: true, ..Modifiers::COMMAND };
        let ca = Modifiers { alt: true, ..Modifiers::COMMAND };
        let cas = Modifiers { alt: true, shift: true, ..Modifiers::COMMAND };
        assert_eq!(key(Key::T, Some(Key::T), ctrl), Some(Act::NextScene));
        assert_eq!(key(Key::W, Some(Key::W), ctrl), Some(Act::CloseScene));
        assert_eq!(key(Key::N, Some(Key::N), cs), Some(Act::NewSession));
        assert_eq!(key(Key::N, Some(Key::N), ctrl), None, "Ctrl+N stays New scene");
        // Ctrl+Shift+[ / ] indent in the script editor: the scenes leave them to it
        assert_eq!(key(Key::CloseCurlyBracket, Some(Key::CloseBracket), cs), None);
        assert_eq!(key(Key::OpenCurlyBracket, None, cs), None);
        assert_eq!(key(Key::PageDown, None, ctrl), Some(Act::NextScene));
        assert_eq!(key(Key::PageUp, None, ctrl), Some(Act::PrevScene));
        assert_eq!(key(Key::Backtick, Some(Key::Backtick), ca), Some(Act::NextPanel));
        assert_eq!(key(Key::Backtick, Some(Key::Backtick), cas), Some(Act::PrevPanel));
        assert_eq!(key(Key::T, Some(Key::T), Modifiers::NONE), None, "T alone is the node thumbnail");
        assert_eq!(key(Key::T, Some(Key::T), Modifiers::ALT), None, "Alt+T is the thumbnails switch");
        assert_eq!(key(Key::OpenBracket, Some(Key::OpenBracket), Modifiers::NONE), None, "[ alone is the brush size");
        assert_eq!(key(Key::S, Some(Key::S), cs), None);
    }

    #[test]
    fn the_next_pane_follows_the_pointer_and_goes_round() {
        let r = |x: f32| egui::Rect::from_min_size(egui::pos2(x, 0.0), egui::vec2(100.0, 100.0));
        let panes = [r(0.0), r(100.0), r(200.0)];
        assert_eq!(next_pane(&panes, Some(egui::pos2(150.0, 50.0)), 1), Some(2));
        assert_eq!(next_pane(&panes, Some(egui::pos2(250.0, 50.0)), 1), Some(0));
        assert_eq!(next_pane(&panes, Some(egui::pos2(50.0, 50.0)), -1), Some(2));
        assert_eq!(next_pane(&panes, None, 1), Some(0));
        assert_eq!(next_pane(&panes, Some(egui::pos2(50.0, 500.0)), -1), Some(2));
        assert_eq!(next_pane(&[], None, 1), None);
    }

    fn space(pressed: bool) -> Event {
        Event::Key { key: Key::Space, physical_key: Some(Key::Space), pressed, repeat: false, modifiers: Modifiers::NONE }
    }

    impl SpaceHold {
        fn filter_space(&mut self, events: &mut Vec<Event>, now: f64, typing: bool, pointer: Option<egui::Pos2>) -> bool {
            self.filter(events, now, typing, pointer, Some(Key::Space))
        }
    }

    #[test]
    fn no_hold_key_lets_space_pass() {
        let mut h = SpaceHold::default();
        let mut ev = vec![space(true), space(false)];
        assert!(!h.filter(&mut ev, 1.0, false, Some(egui::pos2(1.0, 1.0)), None));
        assert_eq!(ev.len(), 2);
    }

    fn is_space(e: &Event, down: bool) -> bool {
        matches!(e, Event::Key { key: Key::Space, pressed, .. } if *pressed == down)
    }

    #[test]
    fn a_space_tap_passes_at_its_release() {
        let mut h = SpaceHold::default();
        let at = Some(egui::pos2(10.0, 20.0));
        let mut ev = vec![space(true)];
        assert!(h.filter_space(&mut ev, 1.0, false, at));
        assert!(ev.is_empty(), "held back while it is down");
        let mut ev = vec![space(false)];
        assert!(!h.filter_space(&mut ev, 1.1, false, at));
        assert_eq!(ev.len(), 2);
        assert!(is_space(&ev[0], true) && is_space(&ev[1], false), "press and release passed on");
    }

    #[test]
    fn space_held_opens_the_panels_menu() {
        let mut h = SpaceHold::default();
        let at = Some(egui::pos2(10.0, 20.0));
        let mut ev = vec![space(true)];
        h.filter_space(&mut ev, 1.0, false, at);
        // the key's repeats while held
        let mut ev = vec![space(true)];
        h.filter_space(&mut ev, 1.2, false, at);
        assert!(ev.is_empty());
        let mut ev = vec![];
        assert!(h.filter_space(&mut ev, 1.05 + HOLD_SECS, false, at));
        assert!(matches!(ev.as_slice(), [Event::PointerButton { button: egui::PointerButton::Secondary, pressed: true, .. }]), "{ev:?}");
        // the right button let go on the next frame
        let mut ev = vec![];
        h.filter_space(&mut ev, 1.5, false, at);
        assert!(matches!(ev.as_slice(), [Event::PointerButton { button: egui::PointerButton::Secondary, pressed: false, .. }]), "{ev:?}");
        // the release of Space is not a tap
        let mut ev = vec![space(false)];
        assert!(!h.filter_space(&mut ev, 1.6, false, at));
        assert!(ev.is_empty());
    }

    #[test]
    fn space_is_left_alone_while_typing_or_with_a_modifier() {
        let mut h = SpaceHold::default();
        let mut ev = vec![space(true), Event::Text(" ".into()), space(false)];
        h.filter_space(&mut ev, 1.0, true, None);
        assert_eq!(ev.len(), 3);
        let mut ev = vec![Event::Key { key: Key::Space, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::CTRL }];
        h.filter_space(&mut ev, 1.0, false, None);
        assert_eq!(ev.len(), 1);
    }

    #[test]
    fn a_lost_focus_forgets_space() {
        let mut h = SpaceHold::default();
        let mut ev = vec![space(true)];
        h.filter_space(&mut ev, 1.0, false, None);
        let mut ev = vec![Event::WindowFocused(false)];
        assert!(!h.filter_space(&mut ev, 1.1, false, None));
        let mut ev = vec![];
        h.filter_space(&mut ev, 3.0, false, Some(egui::pos2(1.0, 1.0)));
        assert!(ev.is_empty(), "no menu after the window lost the keyboard");
    }

    #[test]
    fn a_stored_scene_keeps_its_own_history() {
        let mut st = SceneState::empty(24.0);
        assert!(!st.modified());
        assert!(!st.catch_up(), "nothing changed");
        st.graph.add("Grade1", adam_engine::NodeKind::Grade, vec![], [0.0, 0.0]);
        assert!(st.catch_up());
        assert!(st.modified());
        assert_eq!(st.undo.len(), 1);
        assert!(!st.catch_up(), "the same text again is no step");
    }

    #[test]
    fn the_history_keeps_its_last_steps() {
        let (mut u, mut r, mut s) = (Vec::new(), vec!["x".to_string()], String::new());
        assert!(!push_history(&mut u, &mut r, &mut s, "a".into()), "the first text is taken as is");
        assert_eq!(s, "a");
        for k in 0..MAX_UNDO + 5 {
            assert!(push_history(&mut u, &mut r, &mut s, format!("t{k}")));
        }
        assert_eq!(u.len(), MAX_UNDO);
        assert!(r.is_empty());
    }

    /// Nodes copied in one scene paste into another (the clipboard holds their text).
    #[test]
    fn nodes_copied_in_one_tab_paste_into_another() {
        let mut a = SceneState::empty(25.0);
        let g1 = a.graph.add("Grade1", adam_engine::NodeKind::Grade, vec![], [0.0, 0.0]);
        let b1 = a.graph.add("Blur1", adam_engine::NodeKind::Blur, vec![Some(g1)], [0.0, 60.0]);
        let text = a.graph.copy_nodes(&[g1, b1]).expect("copied");
        let mut b = SceneState::empty(25.0);
        b.graph.add("Other", adam_engine::NodeKind::Grade, vec![], [0.0, 0.0]);
        let new = b.graph.paste_nodes(&text, [100.0, 100.0], None).expect("pasted");
        assert_eq!(new.len(), 2);
        assert_eq!(b.graph.ids().count(), 3);
        assert!(b.catch_up(), "the paste is a step of that scene");
        assert_eq!(a.graph.ids().count(), 2, "the first scene is untouched");
    }

    #[test]
    fn a_new_session_opens_an_empty_scene() {
        let c = new_session_command(Path::new("C:/apps/gear/gear-comp.exe"));
        assert_eq!(c.get_args().count(), 0, "no file: an empty scene");
        assert_eq!(c.get_current_dir(), Some(Path::new("C:/apps/gear")));
    }
}
