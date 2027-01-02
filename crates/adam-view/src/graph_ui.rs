//! Node editor: movable nodes, wires, connection by dragging
//! from the output, add menu on right click, usual zoom and navigation.
//!
//! Navigation: wheel = zoom around the cursor, middle click or Alt+left
//! click (or left click on the background) = pan, F = frame the selection
//! (or the whole graph if nothing is selected), Home = zoom 100 %.
//! ↑ / ↓ walk the tree, Ctrl+click highlights the upstream, Alt+I the node info, Q the file names,
//! X the command box (`nav`).

pub mod nav;

use crate::gutter::Gutter;
use crate::i18n::{fill, t};
use crate::shortcuts::{self as keys, Act};
use crate::thumbs::{ThumbKind, Thumbs};
use adam_engine::{Engine, NodeKind};
use eframe::egui::{self, Align2, Color32, FontId, PointerButton, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use gear_ui::shapes::{self, Geo, Shape};

/// The layout commands (L, U, Shift+X, Ctrl+Up / Down, Alt+B…) and the creation keys' variants.
#[path = "graph_layout_ui.rs"]
pub mod layout;

/// Gear board Adam_08: always two lines, the name and the info line (the type without one);
/// the engine's size, so its layouts line up with what is drawn.
const NODE_W: f32 = adam_engine::NODE_W;
const NODE_H: f32 = adam_engine::NODE_H;
const NODE_H_THUMBS: f32 = 104.0;
const HANDLE: f32 = 6.0;
const DOT_R: f32 = 7.0;
/// A shape's name is cut at this width (graph units), short of the next node of a row.
const SHAPE_NAME_W: f32 = 110.0;

/// The colours a shape is drawn in (`GraphUi::draw_shape`).
struct ShapeLook {
    fill: Color32,
    /// The lines on the shape.
    line: Color32,
    /// Its name, on the graph's background.
    ink: Color32,
    /// Its status point, before the name (Gear).
    status: Option<Color32>,
    /// Its outline, when the graph's style draws one.
    border: Option<Stroke>,
    /// Selected: the colour of the line round it (Gear).
    ring: Option<Color32>,
}

/// A Dot's drawn point: its grab area (DOT_R) divided by 2.5.
const DOT_DRAWN: f32 = 1.0 / 2.5;

#[derive(Clone, Copy, PartialEq)]
enum Side {
    Top,
    /// On the top edge, at this fraction of the width from the left.
    TopAt(f32),
    Left,
    Right,
    Spread,
}
pub(crate) const ZOOM_MIN: f32 = 0.01;
pub(crate) const ZOOM_MAX: f32 = 4.0;

/// Menu commands that act on the graph.
pub enum GraphCmd {
    /// Create Reads (images or sequences), at the center of the graph.
    Import(Vec<std::path::PathBuf>),
    /// Create a catalog node (by its name), connected below the selected node.
    Add(&'static str),
    Copy,
    Cut,
    /// Paste: the text arrives through the Paste event that follows the request to the system.
    Paste,
    Delete,
    SelectAll,
    /// Snap to grid: all nodes (true) or the selection.
    SnapGrid(bool),
    /// Align / distribute the selected nodes relative to each other.
    Align(Align),
    /// New note at the center of the view.
    AddNote,
    /// Backdrop around the selection (or at the center of the view).
    AddBackdrop,
    /// Toolsets: insert one (placed as `Add` places a node: under the selected node, else at the
    /// center of the view; the mouse is on the menu's entry, not where it should go), save the
    /// selection as one (asks its name), rename or delete the user's.
    Toolset(crate::toolsets::Toolset),
    SaveToolset,
    ManageToolsets,
    /// Selection, node info, file names, command box (`nav`).
    Nav(nav::NavCmd),
    /// A layout command (Edit > Node layout, a node's right-click menu).
    Layout(layout::LayoutCmd),
    /// Bookmarks and graph locations (bookmarks.rs).
    Marks(crate::bookmarks::MarkCmd),
    /// Groups, gizmos, Precomp and clones (groups_ui.rs).
    Group(crate::groups_ui::GroupCmd),
}

/// Alignments of the selected nodes (on the first selected for column / row, on the
/// extreme edge for edges), distributions at equal intervals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Align {
    Column,
    Row,
    Left,
    Right,
    Top,
    Bottom,
    SpreadH,
    SpreadV,
}

impl Align {
    /// Each alignment, its label and its shortcut action.
    pub const ALL: [(Align, &'static str, Act); 8] = [
        (Align::Column, "Align in a column (same axis)", Act::AlignColumn),
        (Align::Row, "Align in a row", Act::AlignRow),
        (Align::Left, "Align left edges", Act::AlignLeft),
        (Align::Right, "Align right edges", Act::AlignRight),
        (Align::Top, "Align top edges", Act::AlignTop),
        (Align::Bottom, "Align bottom edges", Act::AlignBottom),
        (Align::SpreadH, "Distribute horizontally", Act::DistributeH),
        (Align::SpreadV, "Distribute vertically", Act::DistributeV),
    ];
}

pub struct GraphUi {
    /// Y pressed without drawing a cut yet: released like that, it connects the selection.
    y_tap: bool,
    /// Last numpad 1-4 press (input, time): a second one soon after goes to the input's node.
    numpad_tap: Option<(usize, f64)>,
    /// Graph area at the last frame (ADAM_TEST_UNDO test automaton).
    pub last_rect: egui::Rect,
    /// The mouse was over the graph this frame: keys read outside the graph (the Dope Sheet's
    /// Alt+D) stay quiet. Taken by the application at the end of each frame.
    pub pointer_over: bool,
    pub pan: Vec2,
    pub zoom: f32,
    /// Active node (shown in the properties panel).
    pub selected: Option<usize>,
    /// Full selection (rectangle, Shift+click).
    pub selection: std::collections::HashSet<usize>,
    marquee: Option<Pos2>,
    /// Message for the status bar (file import...).
    pub notice: Option<String>,
    /// Masks being computed: node, progress 0..1, label (drawn under the node).
    pub ai_progress: Vec<(usize, f32, String)>,
    /// Files dropped on the graph that an add-on is making a task of: where each node goes, the
    /// file's name, the add-on's answer.
    pending_imports: Vec<PendingImport>,
    /// Brush active with the mouse over the image: D and the digits belong to the brush.
    pub paint_keys: bool,
    /// Wire being dragged: start point, and edge scrolling armed (mouse has left this point).
    wire_start: Option<(Pos2, bool)>,
    /// Overview: frame (screen) and scale frozen during a drag.
    overview_lock: Option<(Rect, f32)>,
    /// Node creation shortcuts (preferences): node name → key.
    pub node_keys: std::collections::BTreeMap<String, String>,
    /// Favorite nodes (preferences); `favorites_changed`: changed here (star), to be saved.
    pub favorites: Vec<String>,
    pub favorites_changed: bool,
    /// Click on a thumbnail: (node to display, true = its alpha / mask).
    pub view_request: Option<(usize, bool)>,
    /// Ctrl+Alt+click on a node (or its menu): its properties in a floating window.
    pub float_request: Option<usize>,
    /// The node menu's Flipbook: the node's frames played from memory (flipbook.rs).
    pub flipbook_request: Option<usize>,
    /// Read > Compare with…: (Read, choice), started by the viewer.
    pub compare_request: Option<(usize, crate::compare::Pick)>,
    /// Thumbnails drawn on the previous frame: (node, screen rectangle, is a mask).
    thumb_hits: Vec<(usize, Rect, bool)>,
    /// Tab search: (screen position, text, chosen row).
    /// Node add list with search: (position, text, chosen row, opened by right
    /// click?). Tab and right click open the same list, never two at once.
    search: Option<(Pos2, String, usize, bool)>,
    /// The right-click list's "Show thumbnails" was clicked: the App switches them.
    pub toggle_thumbs: bool,
    /// Node color palette open (C key): screen position.
    color_menu: Option<Pos2>,
    /// Appearance (preferences), updated every frame.
    pub style: crate::prefs::GraphStyle,
    /// Shake: times of horizontal direction changes during the drag.
    shake_turns: Vec<f64>,
    shake_dir: f32,
    shaken: bool,

    pub viewed: Option<usize>,
    /// Command coming from the menus (File / Edit / Node), handled at the next display.
    pub cmd: Option<GraphCmd>,
    drag_from: Option<usize>,
    /// Grabbed input (node, input): it gets reconnected or disconnected.
    drag_input: Option<(usize, usize)>,
    /// Grabbed wire end: (destination node, input, source); dropped on
    /// another node, the connection moves there; in empty space, the wire is disconnected.
    drag_head: Option<(usize, usize, usize)>,
    /// Grabbed wire start: (destination node, input, source); dropped on another node, that
    /// node feeds the input; in empty space, the wire is disconnected.
    drag_tail: Option<(usize, usize, usize)>,
    /// Input wire dropped in empty space: the node chosen in the list connects to it.
    link_to: Option<(usize, usize)>,
    /// Cutter: Y held + left click dragged, path on screen.
    cut_path: Vec<Pos2>,
    /// Node being moved, then node dropped (insertion on a wire).
    dragging_node: Option<usize>,
    /// A Dot just pulled out of a wire (Ctrl + drag on it): it follows the mouse until the release.
    dot_pull: Option<usize>,
    drop_node: Option<usize>,
    /// Paste requested by the menu: we wait a few frames for the Paste event.
    paste_pending: u8,
    thumbs_on: bool,
    /// Snap to the grid the nodes just moved (on release).
    pub snap_drag: bool,
    /// Move in progress: positions without snapping (snapping is computed from them).
    drag_raw: std::collections::HashMap<usize, [f32; 2]>,
    moved: Vec<usize>,
    /// Shift+drag takes the whole downstream of the node, Ctrl+drag the whole upstream.
    drag_group: Vec<usize>,
    /// Alt+drag a node: its copies follow the mouse (no view panning).
    dup_drag: bool,
    /// A command changed the graph (alignment, grid…): history must record it.
    pub acted: bool,
    /// Graph notes (sticky notes).
    pub notes: crate::notes_ui::NotesEdit,
    /// Adam Corpo: nodes locked by someone else (place → owner), Reads of taken shots
    /// (place → (owner, mine?)). Empty in solo.
    pub locked: std::collections::HashMap<usize, String>,
    pub shot_tags: std::collections::HashMap<usize, (String, bool)>,
    menu_pos: Option<Pos2>,
    node_h: f32,
    pub(crate) frame_pending: bool,
    /// Middle click: reframe the whole tree, whatever the selection.
    pub(crate) frame_all_pending: bool,
    startup_frames: u8,
    /// Assistant guide step last framed.
    guide_rev: u64,
    /// "Duplicate for another shot…" dialog open (links_ui.rs).
    pub shot_dialog: Option<crate::links_ui::ShotDialog>,
    /// Toolsets on disk, and the open toolset window (save the selection, manage).
    pub toolsets: crate::toolsets::Library,
    toolset_win: Option<ToolsetWin>,
    /// Ctrl+F: the node search field, while open.
    find: Option<Find>,
    /// Arrows, upstream highlight, inputs cycled by right clicks, node info, command box (`nav`).
    pub nav: nav::NavState,
    /// The selection in the order it was made (splay onto the first / last selected node).
    sel_order: Vec<usize>,
    /// J: the list of bookmarked nodes, while open (bookmarks.rs).
    pub(crate) marks: crate::bookmarks::MarksUi,
    /// The groups opened (Ctrl+Enter), from the top level down: the uids of their Group nodes.
    /// The graph shows the nodes of the last one (empty: the top level).
    pub group_path: Vec<u64>,
    /// Gizmos on disk (groups saved as files), offered by the Node menu and the Tab search.
    pub gizmos: crate::toolsets::Library,
    /// What a group action asks of the window (a file to choose, a render): groups_ui.rs.
    pub group_request: Option<crate::groups_ui::GroupReq>,
    /// File paths, versions, cameras, UDIM import, paste values, expression arrows (files_ui.rs).
    pub files: crate::files_ui::Files,
}

/// Ctrl+F: the text typed, the match the view is on, the text the matches were last taken for (a
/// change goes back to the first match), and whether the box has been shown once (its field takes
/// the keyboard when it opens, not after: another field clicked closes the box).
#[derive(Default)]
struct Find {
    query: String,
    shown: String,
    idx: usize,
    opened: bool,
}

/// Toolset windows: the name of the selection being saved, or the user's toolsets being managed
/// (name being edited, of which toolset).
enum ToolsetWin {
    Save { name: String, ids: Vec<usize>, error: String },
    Manage { editing: Option<(String, String)>, error: String },
}

/// The colour of the "MODEL" tag of the nodes that run a learned model.
const MODEL_COLOR: Color32 = Color32::from_rgb(20, 150, 140);

/// What learned model a node runs, where, and when (the "MODEL" tag's text); None for the nodes
/// that run none (a Tracker with its guide off).
pub fn learned_model(kind: &NodeKind) -> Option<String> {
    match kind {
        NodeKind::Matte(_) => Some(
            // the tag stays (the node's mattes came from the model)
            crate::addons_ai::masks_missing()
                .unwrap_or_else(|| t("Learned model: SAM 2.1 (Meta), on this computer's graphics card, while you click and follow the objects. Renders read the stored matte."))
                .to_string(),
        ),
        NodeKind::Tracker(tp) if !tp.guide.is_empty() => Some(guide_tag()),
        NodeKind::PlanarTracker(pp) if !pp.guide.is_empty() => Some(guide_tag()),
        _ => None,
    }
}

/// The tag's text of a tracker whose guide is on: the model, or that no add-on can run it.
fn guide_tag() -> String {
    crate::addons_ai::guide_missing()
        .unwrap_or_else(|| t("Learned model: TAPNext++ (Google DeepMind), on this computer's graphics card, while tracking (when it is installed). Renders use the stored tracks."))
        .to_string()
}

/// The shape of a node whose output is not a picture but an object of the 3D scene, which others
/// take (a camera, a light, an axis): drawn as what it is, the same drawings as in the other Gear
/// applications. Every other node, the 3D ones that carry a picture included, is a box: a shape
/// stays rare, and is found at a glance.
fn kind_geo(kind: &NodeKind) -> Option<&'static Geo> {
    let shape = match kind {
        NodeKind::Camera(_) => Shape::Camera,
        NodeKind::Light(_) => Shape::Light,
        NodeKind::Axis(_) => Shape::Axis,
        _ => return None,
    };
    Some(shapes::geo(shape, 0.0))
}

/// How large a shape is drawn, a box being 1: as high as one, and larger zoomed out, where it has
/// to be told from the boxes without its name (short of the next row, 30 under a box at the
/// closest).
fn shape_scale(zoom: f32) -> f32 {
    1.2 * (0.5 / zoom.max(1e-3)).clamp(1.0, 1.35)
}

/// The zoom a shape is drawn at, `rect` its rectangle on the screen (`GraphUi::rect_for`).
fn shape_zoom(geo: &Geo, rect: Rect) -> f32 {
    rect.width() / (2.0 * geo.half().x)
}

/// Where a wire from the middle of a shape to `to` meets it.
fn shape_edge(geo: &Geo, rect: Rect, to: Pos2) -> Pos2 {
    geo.edge_toward(rect.center(), shape_zoom(geo, rect), to)
}

/// The colour of the "OFX" tag of the nodes of OpenFX plug-ins.
const OFX_COLOR: Color32 = Color32::from_rgb(70, 95, 185);

/// The colour of the "ADD-ON" tag of the nodes add-ons bring.
const ADDON_COLOR: Color32 = Color32::from_rgb(40, 125, 105);

/// A node's tag at its bottom-right corner: ("MODEL", "OFX" or "ADD-ON", its colour), None for most
/// nodes.
fn node_tag(kind: &NodeKind) -> Option<(&'static str, Color32)> {
    match kind {
        NodeKind::Ofx(_) => Some(("OFX", OFX_COLOR)),
        NodeKind::Addon(_) | NodeKind::Workflow(_) => Some(("ADD-ON", ADDON_COLOR)),
        k if learned_model(k).is_some() => Some(("MODEL", MODEL_COLOR)),
        _ => None,
    }
}

/// The text under the mouse on a node's tag: the learned model it runs, its OpenFX plug-in or its add-on.
fn node_tag_text(kind: &NodeKind) -> Option<String> {
    match kind {
        NodeKind::Ofx(op) => Some(crate::ofx_ui::tag_text(op, false)),
        NodeKind::Addon(op) => Some(crate::ofx_ui::tag_text(op, true)),
        NodeKind::Workflow(_) => Some(t("The node's add-on computes it when you press Run. Renders read the stored result.").to_string()),
        k => learned_model(k),
    }
}

pub(crate) fn kind_color(kind: &NodeKind) -> Color32 {
    match kind {
        NodeKind::Read { .. } => Color32::from_rgb(120, 90, 60),
        NodeKind::Shuffle { .. } => Color32::from_rgb(70, 110, 110),
        NodeKind::Grade | NodeKind::GradeClassic(_) | NodeKind::Invert(_) | NodeKind::Saturation(_) | NodeKind::Clamp(_) | NodeKind::HueShift(_) | NodeKind::Ocio(_) => Color32::from_rgb(60, 110, 70),
        NodeKind::ChromaKeyer(_) => Color32::from_rgb(60, 140, 80),
        NodeKind::LayerBlend(_) => Color32::from_rgb(110, 90, 140),
        NodeKind::PhotoAdjust(_) => Color32::from_rgb(60, 110, 70),
        NodeKind::ColorGrade(_) => Color32::from_rgb(0, 121, 255),
        NodeKind::ColorOp(_) => Color32::from_rgb(60, 120, 150),
        NodeKind::Roto { .. } => Color32::from_rgb(70, 120, 150),
        NodeKind::RotoPaint { .. } => Color32::from_rgb(90, 120, 160),
        NodeKind::HardShuffle(_) => Color32::from_rgb(120, 95, 150),
        NodeKind::Remove(_) => Color32::from_rgb(110, 100, 145),
        NodeKind::Chromatic(_) => Color32::from_rgb(160, 60, 160),
        NodeKind::Ramp(_) | NodeKind::Noise(_) | NodeKind::Grid(_) => Color32::from_rgb(110, 110, 140),
        NodeKind::DataMask(_) => Color32::from_rgb(120, 100, 140),
        NodeKind::Glow(_) => Color32::from_rgb(160, 130, 60),
        NodeKind::Flare(_) | NodeKind::PhysicalFlare(_) => Color32::from_rgb(170, 110, 50),
        NodeKind::Caustics(_) => Color32::from_rgb(60, 140, 160),
        NodeKind::DigitalFilm(_) => Color32::from_rgb(130, 187, 200),
        NodeKind::Decal(_) => Color32::from_rgb(70, 125, 120),
        NodeKind::Texture(_) => Color32::from_rgb(85, 115, 140),
        NodeKind::Transform(_) | NodeKind::Reformat(_) | NodeKind::Crop(_) | NodeKind::CropFactor(_) | NodeKind::GridWarp(_) | NodeKind::LensDistortion(_) | NodeKind::STMap(_) | NodeKind::Tracker(_) | NodeKind::CornerPin(_) | NodeKind::PlanarTracker(_) | NodeKind::CameraTracker(_) | NodeKind::Measure(_) => Color32::from_rgb(125, 105, 165),
        NodeKind::Camera(_) | NodeKind::Card(_) | NodeKind::Scene | NodeKind::Render3D(_) | NodeKind::Axis(_) | NodeKind::Project(_) | NodeKind::ReadGeo(_) | NodeKind::PositionToPoints(_) | NodeKind::ScatterPoints(_) => Color32::from_rgb(70, 135, 110),
        NodeKind::Constant(_) => Color32::from_gray(105),
        NodeKind::Erode(_) | NodeKind::MaskEdge(_) => Color32::from_rgb(70, 80, 130),
        NodeKind::Expression(_) => Color32::from_rgb(95, 120, 95),
        NodeKind::Kernel(_) => Color32::from_rgb(80, 130, 110),
        NodeKind::Workflow(_) => Color32::from_rgb(175, 85, 125),
        NodeKind::Bokeh(_) => Color32::from_rgb(255, 207, 0),
        NodeKind::VectorBlur(_) => Color32::from_rgb(80, 95, 150),
        NodeKind::VectorGenerator(_) | NodeKind::Retime(_) | NodeKind::TemporalSmooth(_) | NodeKind::TimeOffset { .. } => Color32::from_rgb(95, 110, 165),
        NodeKind::Raw(_) => Color32::from_rgb(150, 110, 70),
        NodeKind::Mask(_) => Color32::from_rgb(120, 120, 130),
        NodeKind::RampP(_) => Color32::from_rgb(110, 110, 110),
        NodeKind::Relight(_) => Color32::from_rgb(170, 140, 70),
        NodeKind::LightMix(_) => Color32::from_rgb(200, 150, 60),
        NodeKind::Light(_) => Color32::from_rgb(190, 160, 60),
        NodeKind::Blur => Color32::from_rgb(70, 80, 130),
        NodeKind::Merge | NodeKind::AddMix(_) | NodeKind::ZMerge(_) => Color32::from_rgb(110, 80, 120),
        NodeKind::Cryptomatte { .. } => Color32::from_rgb(70, 150, 70),
        NodeKind::Write { .. } => Color32::from_rgb(196, 160, 40),
        NodeKind::LobeLight => Color32::from_rgb(170, 140, 60),
        NodeKind::Dot => Color32::from_gray(150),
        NodeKind::Group(_) | NodeKind::GroupInput(_) | NodeKind::GroupOutput => crate::groups_ui::GROUP_COLOR,
        NodeKind::LobeRebuild => Color32::from_rgb(90, 120, 150),
        NodeKind::Premult(_) | NodeKind::Unpremult(_) => Color32::from_rgb(110, 100, 145),
        NodeKind::Switch(_) | NodeKind::Dissolve(_) => Color32::from_rgb(110, 80, 120),
        NodeKind::FrameHold(_) | NodeKind::FrameRange(_) => Color32::from_rgb(95, 110, 165),
        NodeKind::Keyer(_) => Color32::from_rgb(60, 140, 80),
        NodeKind::Matte(_) => Color32::from_rgb(140, 190, 230),
        NodeKind::AiCryptomatte(_) => Color32::from_rgb(120, 170, 220),
        NodeKind::Sharpen(_) | NodeKind::Median(_) => Color32::from_rgb(70, 80, 130),
        // a node type of a newer Gear Comp: warning colour
        NodeKind::Unknown { .. } => UNKNOWN_COLOR,
        NodeKind::Text(_) => Color32::from_rgb(150, 150, 95),
        NodeKind::Ofx(_) => Color32::from_rgb(95, 105, 160),
        NodeKind::Addon(_) => Color32::from_rgb(80, 135, 120),
        NodeKind::DiskCache(_) => Color32::from_rgb(85, 125, 125),
        // the scene's views: the colours of left (red) and right (green) mixed
        NodeKind::JoinViews(_) | NodeKind::OneView(_) | NodeKind::ShuffleViews(_) => Color32::from_rgb(150, 125, 85),
    }
}

/// The families the Node menu lists the node types under, in the menu's order. The Tab list stays
/// one alphabetical list: its way in is typing a name.
pub const FAMILIES: [&str; 14] = [
    "Image",
    "Colour",
    "Filter",
    "Keying and masks",
    "Merge and channels",
    "Transform and tracking",
    "Time",
    "3D",
    "Lighting",
    "Code",
    "Output",
    "Add-ons",
    "OFX",
    "Other",
];

/// The family of [`FAMILIES`] a node type is listed under. No catch-all arm: a new node type
/// chooses its family here, or the build says so.
pub fn kind_family(kind: &NodeKind) -> &'static str {
    match kind {
        NodeKind::Read { .. } | NodeKind::Constant(_) | NodeKind::Noise(_) | NodeKind::Ramp(_) | NodeKind::RampP(_) | NodeKind::Grid(_) | NodeKind::Text(_) | NodeKind::Raw(_) => "Image",
        NodeKind::Grade | NodeKind::GradeClassic(_) | NodeKind::Invert(_) | NodeKind::Saturation(_) | NodeKind::Clamp(_) | NodeKind::HueShift(_) | NodeKind::Ocio(_) | NodeKind::PhotoAdjust(_) | NodeKind::ColorGrade(_) | NodeKind::ColorOp(_) => "Colour",
        NodeKind::Blur
        | NodeKind::Glow(_)
        | NodeKind::Sharpen(_)
        | NodeKind::Median(_)
        | NodeKind::Erode(_)
        | NodeKind::MaskEdge(_)
        | NodeKind::Bokeh(_)
        | NodeKind::VectorBlur(_)
        | NodeKind::Chromatic(_)
        | NodeKind::DigitalFilm(_)
        | NodeKind::Flare(_)
        | NodeKind::PhysicalFlare(_)
        | NodeKind::Caustics(_) => "Filter",
        NodeKind::ChromaKeyer(_) | NodeKind::Keyer(_) | NodeKind::Matte(_) | NodeKind::Roto { .. } | NodeKind::RotoPaint { .. } | NodeKind::Mask(_) | NodeKind::DataMask(_) | NodeKind::Cryptomatte { .. } | NodeKind::AiCryptomatte(_) => "Keying and masks",
        NodeKind::Merge
        | NodeKind::AddMix(_)
        | NodeKind::ZMerge(_)
        | NodeKind::LayerBlend(_)
        | NodeKind::Shuffle { .. }
        | NodeKind::HardShuffle(_)
        | NodeKind::Remove(_)
        | NodeKind::Premult(_)
        | NodeKind::Unpremult(_)
        | NodeKind::Switch(_)
        | NodeKind::Dissolve(_)
        | NodeKind::Dot => "Merge and channels",
        NodeKind::Transform(_)
        | NodeKind::Reformat(_)
        | NodeKind::Crop(_)
        | NodeKind::CropFactor(_)
        | NodeKind::GridWarp(_)
        | NodeKind::LensDistortion(_)
        | NodeKind::STMap(_)
        | NodeKind::Tracker(_)
        | NodeKind::CornerPin(_)
        | NodeKind::PlanarTracker(_)
        | NodeKind::CameraTracker(_)
        | NodeKind::Measure(_) => "Transform and tracking",
        NodeKind::Retime(_) | NodeKind::TemporalSmooth(_) | NodeKind::TimeOffset { .. } | NodeKind::FrameHold(_) | NodeKind::FrameRange(_) | NodeKind::VectorGenerator(_) => "Time",
        NodeKind::Camera(_) | NodeKind::Card(_) | NodeKind::Scene | NodeKind::Render3D(_) | NodeKind::Axis(_) | NodeKind::Project(_) | NodeKind::ReadGeo(_) | NodeKind::PositionToPoints(_) | NodeKind::ScatterPoints(_) | NodeKind::Decal(_) | NodeKind::Texture(_) => "3D",
        NodeKind::Relight(_) | NodeKind::LightMix(_) | NodeKind::Light(_) | NodeKind::LobeLight | NodeKind::LobeRebuild => "Lighting",
        NodeKind::Expression(_) | NodeKind::Kernel(_) => "Code",
        NodeKind::Write { .. } => "Output",
        // OpenFX plug-ins: the Node menu lists them by their own grouping
        NodeKind::Ofx(_) => "OFX",
        NodeKind::Addon(_) | NodeKind::Workflow(_) => "Add-ons",
        NodeKind::Unknown { .. } | NodeKind::DiskCache(_) | NodeKind::Group(_) | NodeKind::GroupInput(_) | NodeKind::GroupOutput => "Other",
        NodeKind::JoinViews(_) | NodeKind::OneView(_) | NodeKind::ShuffleViews(_) => "Merge and channels",
    }
}

/// The catalogue by family, for the Node menu: each family of [`FAMILIES`] that has node types,
/// with their names (alphabetical, as the catalogue) and their colours in the graph.
pub fn catalog_by_family(engine: &Engine) -> Vec<(&'static str, Vec<(&'static str, Color32)>)> {
    let catalog = node_catalog(engine);
    FAMILIES.iter().map(|f| (*f, catalog.iter().filter(|(_, k)| kind_family(k) == *f).map(|(n, k)| (*n, kind_color(k))).collect::<Vec<_>>())).filter(|(_, names)| !names.is_empty()).collect()
}

/// Unknown node (newer Gear Comp) and missing file: the warning colours of the graph.
pub const UNKNOWN_COLOR: Color32 = Color32::from_rgb(200, 120, 30);
const MISSING_COLOR: Color32 = Color32::from_rgb(220, 60, 50);
/// Badge of a node with a warning (an output folder to make, a camera file gone…).
const WARNING_COLOR: Color32 = Color32::from_rgb(225, 165, 35);
/// Height added to a node's body for its label (graph units, as NODE_H).
const LABEL_H: f32 = 14.0;

/// A file an add-on is making a task of (`workflow_ui::import`).
struct PendingImport {
    rx: std::sync::mpsc::Receiver<Result<NodeKind, String>>,
    at: Vec2,
    file: String,
    /// The scene it was dropped on (`Engine::scene_session`): its node goes there.
    scene: u64,
}

impl GraphUi {
    /// The node running the task an add-on made of `file`, at `at` (graph units), selected; named
    /// as the Add path names a node (Deblur3), never like an existing node.
    fn add_workflow_node(&mut self, engine: &mut adam_engine::Engine, kind: NodeKind, file: &str, at: Vec2) {
        let base = crate::workflow_ui::node_base_name(&kind).unwrap_or_else(|| "Task".into());
        let name = format!("{base}{}", engine.graph.ids().count() + 1);
        let name = if engine.graph.ids().any(|i| engine.graph.get(i).is_some_and(|n| n.name == name)) { engine.graph.unique_name(&base) } else { name };
        let inputs = vec![None; kind.input_names().len()];
        let nid = engine.graph.add(&name, kind, inputs, [at.x - NODE_W * 0.5, at.y]);
        self.selection.clear();
        self.selection.insert(nid);
        self.selected = Some(nid);
        self.notice = Some(fill(t("{}: added to the add-on's workflows; the node {} runs it"), &[&file, &name]));
    }

    /// The files being made into tasks: their nodes once the answer came, the reason when it
    /// could not be.
    fn follow_imports(&mut self, engine: &mut adam_engine::Engine, ctx: &egui::Context) {
        self.pending_imports.retain(|p| p.scene == engine.scene_session || engine.open_sessions.contains(&p.scene));
        let mut k = 0;
        while k < self.pending_imports.len() {
            if self.pending_imports[k].scene != engine.scene_session {
                // its scene is in another tab: when that tab is shown
                k += 1;
                continue;
            }
            match self.pending_imports[k].rx.try_recv() {
                Ok(Ok(kind)) => {
                    let p = self.pending_imports.remove(k);
                    self.add_workflow_node(engine, kind, &p.file, p.at);
                }
                Ok(Err(e)) => {
                    let p = self.pending_imports.remove(k);
                    self.notice = Some(fill(t("{}: {}"), &[&p.file, &e]));
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.pending_imports.remove(k);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => k += 1,
            }
        }
        if !self.pending_imports.is_empty() {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
    }

    pub fn new(viewed: Option<usize>) -> Self {
        Self {
            pan: Vec2::new(20.0, 20.0),
            zoom: 1.0,
            selected: None,
            selection: Default::default(),
            marquee: None,
            notice: None,
            ai_progress: Vec::new(),
            pending_imports: Vec::new(),
            paint_keys: false,
            last_rect: egui::Rect::NOTHING,
            pointer_over: false,
            wire_start: None,
            overview_lock: None,
            node_keys: Default::default(),
            favorites: Vec::new(),
            favorites_changed: false,
            view_request: None,
            float_request: None,
            flipbook_request: None,
            compare_request: None,
            thumb_hits: Vec::new(),
            search: None,
            color_menu: None,
            style: Default::default(),
            shake_turns: Vec::new(),
            shake_dir: 0.0,
            shaken: false,

            viewed,
            cmd: None,
            drag_from: None,
            drag_input: None,
            drag_head: None,
            drag_tail: None,
            link_to: None,
            cut_path: Vec::new(),
            dragging_node: None,
            dot_pull: None,
            drop_node: None,
            paste_pending: 0,
            thumbs_on: true,
            toggle_thumbs: false,
            snap_drag: true,
            drag_raw: std::collections::HashMap::new(),
            moved: Vec::new(),
            drag_group: Vec::new(),
            dup_drag: false,
            acted: false,
            notes: Default::default(),
            locked: Default::default(),
            shot_tags: Default::default(),
            menu_pos: None,
            node_h: NODE_H,
            frame_pending: true,
            frame_all_pending: false,
            startup_frames: 3,
            guide_rev: 0,
            toolsets: crate::toolsets::Library::from_env(),
            toolset_win: None,
            find: None,
            nav: Default::default(),
            marks: Default::default(),
            group_path: Vec::new(),
            gizmos: crate::toolsets::Library::gizmos_from_env(),
            group_request: None,
            shot_dialog: None,
            numpad_tap: None,
            y_tap: false,
            sel_order: Vec::new(),
            files: Default::default(),
        }
    }

    /// Y: the last clicked node is the source, connected into every other selected node, each on a
    /// free input of it (main first, then A / mask…). A node with no free input is left as it is,
    /// unless `replace` (Shift+Y): then its main input is replaced. With two nodes, when that way
    /// cannot be (the other has no input, or it would make a loop), the other way round.
    fn connect_selection(&mut self, engine: &mut Engine, replace: bool) {
        let src = self.selected.filter(|s| self.selection.contains(s)).or_else(|| self.selection.iter().copied().max());
        crate::trace(&format!("Y: selection {:?}, source {:?}", self.selection, src));
        let Some(src) = src.filter(|_| self.selection.len() >= 2) else {
            self.notice = Some(t("Y: select the nodes to feed, then Shift+click the source").into());
            return;
        };
        let mut dsts: Vec<usize> = self.selection.iter().copied().filter(|&s| s != src).collect();
        dsts.sort_by(|a, b| {
            let x = |i: &usize| engine.graph.get(*i).map(|n| n.pos[0]).unwrap_or(0.0);
            x(a).total_cmp(&x(b))
        });
        let name = |g: &adam_engine::Graph, i: usize| g.get(i).map(|n| n.name.clone()).unwrap_or_default();
        let (mut done, mut left) = (Vec::new(), Vec::new());
        for &dst in &dsts {
            if free_input(&engine.graph, dst, replace).is_some_and(|k| engine.graph.connect(src, dst, k)) {
                done.push(format!("{} → {}", name(&engine.graph, src), name(&engine.graph, dst)));
            } else if dsts.len() == 1 && free_input(&engine.graph, src, replace).is_some_and(|k| engine.graph.connect(dst, src, k)) {
                done.push(format!("{} → {}", name(&engine.graph, dst), name(&engine.graph, src)));
            } else {
                left.push(name(&engine.graph, dst));
            }
        }
        self.notice = Some(match (done.is_empty(), left.is_empty()) {
            (false, true) => fill(t("Y: {}"), &[&done.join(", ")]),
            (false, false) => fill(t("Y: {} (not connected: {})"), &[&done.join(", "), &left.join(", ")]),
            _ => fill(t("Y: {} cannot take {} (no free input, or it would make a loop; Shift+Y replaces the main input)"), &[&left.join(", "), &name(&engine.graph, src)]),
        });
    }

    /// Selects `id` and centers the graph on it (middle click on a viewer input, numpad key twice).
    pub fn focus_node(&mut self, id: usize) {
        self.selected = Some(id);
        self.selection = [id].into_iter().collect();
        self.frame_pending = true;
    }

    /// The group the graph shows: the uid of its Group node, 0 for the top level.
    pub fn open_group(&self) -> u64 {
        self.group_path.last().copied().unwrap_or(0)
    }

    /// The nodes of the group the graph shows: only they are drawn and handled.
    pub fn view_ids(&self, engine: &Engine) -> Vec<usize> {
        let g = self.open_group();
        engine.graph.ids().filter(|&i| engine.graph.get(i).is_some_and(|n| n.group == g)).collect()
    }

    /// Is node `id` in the group the graph shows?
    pub fn in_view(&self, engine: &Engine, id: usize) -> bool {
        engine.graph.get(id).is_some_and(|n| n.group == self.open_group())
    }

    /// Reframes the whole graph (after opening a scene).
    pub fn frame_all(&mut self) {
        self.frame_all_pending = true;
    }

    /// Graph → screen coordinates.
    fn to_screen(&self, origin: Pos2, p: [f32; 2]) -> Pos2 {
        origin + self.pan + Vec2::new(p[0], p[1]) * self.zoom
    }

    /// Screen → graph coordinates.
    fn to_graph(&self, origin: Pos2, p: Pos2) -> Vec2 {
        (p - origin - self.pan) / self.zoom
    }

    fn node_rect(&self, origin: Pos2, pos: [f32; 2], h: f32) -> Rect {
        Rect::from_min_size(self.to_screen(origin, pos), Vec2::new(NODE_W, h) * self.zoom)
    }

    fn shows_thumb(&self, n: &adam_engine::Node) -> bool {
        self.thumbs_on && n.thumb && n.kind != NodeKind::Dot && kind_geo(&n.kind).is_none()
    }

    /// The node and its whole downstream (`down`) or its whole upstream, following the wires.
    fn linked_nodes(engine: &Engine, id: usize, down: bool) -> Vec<usize> {
        let mut out = vec![id];
        let mut k = 0;
        // (the wires of this graph level: not the links of a group to its nodes)
        let level = engine.graph.get(id).map(|n| n.group).unwrap_or(0);
        while k < out.len() {
            let cur = out[k];
            let next: Vec<usize> = if down {
                engine.graph.ids().filter(|&i| engine.graph.get(i).is_some_and(|n| n.group == level && n.inputs.iter().take(n.kind.input_names().len()).any(|s| *s == Some(cur)))).collect()
            } else {
                engine.graph.get(cur).map(|n| n.inputs.iter().take(n.kind.input_names().len()).flatten().copied().collect()).unwrap_or_default()
            };
            for n in next {
                if !out.contains(&n) {
                    out.push(n);
                }
            }
            k += 1;
        }
        out
    }

    /// Aligns or distributes the selected nodes (at least two). Column / row: on the axis of the
    /// active node (the last clicked); edges: on the most extreme; distribute: first and last
    /// stay in place, the others at equal intervals (centers).
    pub fn align_nodes(&mut self, engine: &mut Engine, a: Align) {
        self.acted = true;
        let ids: Vec<usize> = self.selection.iter().copied().collect();
        if ids.len() < 2 {
            self.notice = Some(t("Align: select at least two nodes").into());
            return;
        }
        // rectangles in graph units (center x, top, width, height)
        let geo: Vec<(usize, Rect)> = ids.iter().filter_map(|&i| engine.graph.get(i).map(|n| (i, self.graph_rect(n)))).collect();
        let anchor = self.selected.and_then(|s| geo.iter().find(|(i, _)| *i == s)).map(|(_, r)| *r).unwrap_or(geo[0].1);
        let mut target: Vec<(usize, Rect)> = geo.clone();
        match a {
            Align::Column => target.iter_mut().for_each(|(_, r)| *r = r.translate(Vec2::new(anchor.center().x - r.center().x, 0.0))),
            Align::Row => target.iter_mut().for_each(|(_, r)| *r = r.translate(Vec2::new(0.0, anchor.center().y - r.center().y))),
            Align::Left => {
                let x = geo.iter().map(|(_, r)| r.min.x).fold(f32::MAX, f32::min);
                target.iter_mut().for_each(|(_, r)| *r = r.translate(Vec2::new(x - r.min.x, 0.0)));
            }
            Align::Right => {
                let x = geo.iter().map(|(_, r)| r.max.x).fold(f32::MIN, f32::max);
                target.iter_mut().for_each(|(_, r)| *r = r.translate(Vec2::new(x - r.max.x, 0.0)));
            }
            Align::Top => {
                let y = geo.iter().map(|(_, r)| r.min.y).fold(f32::MAX, f32::min);
                target.iter_mut().for_each(|(_, r)| *r = r.translate(Vec2::new(0.0, y - r.min.y)));
            }
            Align::Bottom => {
                let y = geo.iter().map(|(_, r)| r.max.y).fold(f32::MIN, f32::max);
                target.iter_mut().for_each(|(_, r)| *r = r.translate(Vec2::new(0.0, y - r.max.y)));
            }
            Align::SpreadH | Align::SpreadV => {
                let hz = a == Align::SpreadH;
                let c = |r: &Rect| if hz { r.center().x } else { r.center().y };
                target.sort_by(|p, q| c(&p.1).partial_cmp(&c(&q.1)).unwrap_or(std::cmp::Ordering::Equal));
                let (c0, c1) = (c(&target[0].1), c(&target[target.len() - 1].1));
                let n = (target.len() - 1) as f32;
                for (k, (_, r)) in target.iter_mut().enumerate() {
                    let want = c0 + (c1 - c0) * k as f32 / n;
                    let d = want - c(r);
                    *r = r.translate(if hz { Vec2::new(d, 0.0) } else { Vec2::new(0.0, d) });
                }
            }
        }
        for (id, r) in target {
            if let Some(n) = engine.graph.get_mut(id) {
                n.pos = if n.kind == NodeKind::Dot {
                    [r.center().x, r.center().y]
                } else if kind_geo(&n.kind).is_some() {
                    [r.center().x - NODE_W * 0.5, r.center().y - NODE_H * 0.5]
                } else {
                    [r.min.x, r.min.y]
                };
            }
        }
    }

    /// Snaps nodes to the graph grid (step of 50): each goes to the nearest point
    /// (horizontal center, top of the node; center of a Dot), the tree's layout is kept; if
    /// the spot is taken, the nearest free spot (no overlap).
    pub fn snap_to_grid(&mut self, engine: &mut Engine, ids: &[usize]) {
        self.acted = true;
        const G: f32 = 50.0;
        let geom = |n: &adam_engine::Node| -> ([f32; 2], Vec2, bool) {
            if n.kind == NodeKind::Dot {
                (n.pos, Vec2::splat(2.0 * DOT_R), true)
            } else {
                ([n.pos[0] + NODE_W * 0.5, n.pos[1]], Vec2::new(NODE_W, self.body_h(n)), false)
            }
        };
        let rect_at = |a: [f32; 2], size: Vec2, dot: bool| {
            if dot {
                Rect::from_center_size(Pos2::new(a[0], a[1]), size)
            } else {
                Rect::from_min_size(Pos2::new(a[0] - size.x * 0.5, a[1]), size)
            }
        };
        // obstacles: the nodes not being moved
        let mut placed: Vec<Rect> = self
            .view_ids(engine)
            .into_iter()
            .filter(|i| !ids.contains(i))
            .filter_map(|i| engine.graph.get(i).map(|n| {
                let (a, s, d) = geom(n);
                rect_at(a, s, d)
            }))
            .collect();
        let mut order: Vec<(usize, [f32; 2], Vec2, bool)> = ids.iter().filter_map(|&i| engine.graph.get(i).map(|n| {
            let (a, s, d) = geom(n);
            (i, a, s, d)
        })).collect();
        order.sort_by(|a, b| (a.1[1], a.1[0]).partial_cmp(&(b.1[1], b.1[0])).unwrap_or(std::cmp::Ordering::Equal));
        let mut offsets: Vec<(i32, i32)> = (-8..=8).flat_map(|dy| (-8..=8).map(move |dx| (dx, dy))).collect();
        for (id, a, size, dot) in order {
            let base = [(a[0] / G).round() * G, (a[1] / G).round() * G];
            offsets.sort_by(|p, q| {
                let d = |o: &(i32, i32)| (base[0] + o.0 as f32 * G - a[0]).powi(2) + (base[1] + o.1 as f32 * G - a[1]).powi(2);
                d(p).partial_cmp(&d(q)).unwrap_or(std::cmp::Ordering::Equal)
            });
            let spot = offsets
                .iter()
                .map(|o| [base[0] + o.0 as f32 * G, base[1] + o.1 as f32 * G])
                .find(|c| {
                    let r = rect_at(*c, size, dot).expand(4.0);
                    !placed.iter().any(|p| p.intersects(r))
                })
                .unwrap_or(base);
            placed.push(rect_at(spot, size, dot));
            if let Some(n) = engine.graph.get_mut(id) {
                n.pos = if dot { spot } else { [spot[0] - NODE_W * 0.5, spot[1]] };
            }
        }
    }

    /// Rectangle of a node in graph units (`body_h` high: thumbnail and label included); a Dot
    /// is a small square centered on its position; a shape (a camera, a light, an axis) is in the
    /// middle of the box another node would fill, so the wires and the layouts are the same.
    fn graph_rect(&self, n: &adam_engine::Node) -> Rect {
        if n.kind == NodeKind::Dot {
            Rect::from_center_size(Pos2::new(n.pos[0], n.pos[1]), Vec2::splat(2.0 * DOT_R))
        } else if let Some(geo) = kind_geo(&n.kind) {
            Rect::from_center_size(Pos2::new(n.pos[0] + NODE_W * 0.5, n.pos[1] + NODE_H * 0.5), geo.half() * 2.0 * shape_scale(self.zoom))
        } else {
            Rect::from_min_size(Pos2::new(n.pos[0], n.pos[1]), Vec2::new(NODE_W, self.body_h(n)))
        }
    }

    /// New backdrop: around the selected nodes (margin, title space), otherwise at `at`.
    fn add_backdrop(&mut self, engine: &mut Engine, at: Vec2) {
        let mut sel: Vec<usize> = self.selection.iter().copied().collect();
        if sel.is_empty() {
            sel.extend(self.selected);
        }
        let around = sel.iter().filter_map(|&i| engine.graph.get(i).map(|n| self.graph_rect(n))).reduce(|a, b| a.union(b));
        let (pos, size) = match around {
            Some(r) => ([r.min.x - 40.0, r.min.y - 70.0], [r.width() + 80.0, r.height() + 110.0]),
            None => ([at.x - 200.0, at.y - 130.0], [400.0, 260.0]),
        };
        engine.graph.notes.push(adam_engine::StickyNote {
            pos,
            size,
            text: t("Backdrop").into(),
            color: [120, 140, 170],
            font_size: 22.0,
            backdrop: true,
            group: self.open_group(),
            ..Default::default()
        });
        self.notes.sel = Some(engine.graph.notes.len() - 1);
        self.acted = true;
    }

    /// Screen rectangle of a node (`graph_rect` on screen); a Dot shrinks with the zoom.
    pub(crate) fn rect_for(&self, origin: Pos2, n: &adam_engine::Node) -> Rect {
        if n.kind == NodeKind::Dot {
            // shrinks with the nodes when zoomed out (4 px at least, to stay grabbable)
            Rect::from_center_size(self.to_screen(origin, n.pos), Vec2::splat((2.0 * DOT_R * self.zoom).max(4.0)))
        } else if kind_geo(&n.kind).is_some() {
            let r = self.graph_rect(n);
            Rect::from_min_size(self.to_screen(origin, [r.min.x, r.min.y]), r.size() * self.zoom)
        } else {
            self.node_rect(origin, n.pos, self.body_h(n))
        }
    }

    /// Height of a node's body (graph units): with its thumbnail, and a line more for its label.
    /// The one place that knows it: hit-testing, drawing, framing, aligning and placing a node
    /// under another all go through here (or `graph_rect`).
    fn body_h(&self, n: &adam_engine::Node) -> f32 {
        // a line more for a Read's or a Write's file name (Q)
        let file = if nav::shows_file(n) { LABEL_H } else { 0.0 };
        if self.shows_thumb(n) {
            return file + if Self::has_label(n) { NODE_H_THUMBS + LABEL_H } else { NODE_H_THUMBS };
        }
        // the name alone; a line more for the label the user wrote
        file + if Self::has_label(n) { NODE_H + LABEL_H } else { NODE_H }
    }

    /// The node shows a label in its body, under its name (a Dot's label titles its thumbnail
    /// instead; a shape's is beside it, `draw_shape`).
    fn has_label(n: &adam_engine::Node) -> bool {
        n.kind != NodeKind::Dot && kind_geo(&n.kind).is_none() && !n.label.trim().is_empty()
    }

    /// A shape's name, on its right: where it is and its text. None zoomed out past reading it.
    fn shape_name(&self, painter: &egui::Painter, n: &adam_engine::Node, r: Rect, ink: Color32) -> Option<(Rect, std::sync::Arc<egui::Galley>)> {
        let z = self.zoom;
        if z < 0.35 {
            return None;
        }
        let gear = self.style.background == crate::prefs::GraphStyle::default().background;
        let family = if gear { crate::theme::bold_family() } else { crate::theme::node_family() };
        let font = FontId::new((13.0 * self.style.text_size / 13.0 * z).max(6.0), family);
        // (cut before the next node of a row spaced as the grid spaces them)
        let galley = painter.layout_no_wrap(fit_text(painter, &n.name, &font, SHAPE_NAME_W * z), font, ink);
        let left = r.max.x + if gear { 26.0 } else { 10.0 } * z;
        Some((Rect::from_min_size(Pos2::new(left, r.center().y - galley.size().y * 0.5), galley.size()), galley))
    }

    /// A camera, a light or an axis: its shape in the node's colour, its name on the right and
    /// under it the label the user wrote.
    fn draw_shape(&self, painter: &egui::Painter, geo: &Geo, n: &adam_engine::Node, r: Rect, look: ShapeLook) {
        let (z, mid) = (self.zoom, r.center());
        let (zs, small) = (shape_zoom(geo, r), z < 0.35);
        // (an outline in the shape's own colour smooths its edges; one put aside is see-through,
        // and it would show)
        let outline = if look.fill.is_opaque() { Stroke::new(1.0, look.fill) } else { Stroke::NONE };
        shapes::draw(painter, geo, mid, zs, &shapes::Look { fill: look.fill, outline, line: look.line, rule: Color32::TRANSPARENT, dashed: false, small });
        if let Some(border) = look.border {
            geo.outline(painter, mid, zs, border, false);
        }
        if let Some(ring) = look.ring {
            let around = shapes::Around { away: 3.0 * z.max(0.5) + 1.0, small, card: None };
            geo.contour(painter, mid, zs, around, Stroke::new(2.0, ring));
        }
        let ink = if n.disabled { look.ink.gamma_multiply(0.4) } else { look.ink };
        let Some((at, galley)) = self.shape_name(painter, n, r, ink) else { return };
        if let Some(status) = look.status {
            painter.circle_filled(Pos2::new(r.max.x + 14.0 * z, mid.y), 3.0 * z.max(0.5), status);
        }
        painter.galley(at.min, galley, ink);
        if n.disabled {
            painter.line_segment([at.left_center(), at.right_center()], Stroke::new(1.0, ink));
        }
        if !n.label.trim().is_empty() {
            let font = FontId::new((10.0 * self.style.text_size / 13.0 * z).max(6.0), crate::theme::node_family());
            let text = fit_text(painter, n.label.trim(), &font, SHAPE_NAME_W * z);
            painter.text(at.left_bottom(), Align2::LEFT_TOP, text, font, ink.gamma_multiply(0.7));
        }
    }

    /// Position of an input, usual sides: main input on top (a Merge's A beside its B
    /// there), mask / albedo on the right. Side inputs are at the middle of the
    /// node height (unfolded thumbnail included).
    fn input_pos(kind: &NodeKind, rect: Rect, i: usize, n: usize, z: f32) -> Pos2 {
        // side inputs at the middle of the node height (unfolded thumbnail included)
        let y_side = rect.center().y;
        let _ = z;
        // a shape's one input: on its outline, above its middle
        if let Some(geo) = kind_geo(kind) {
            return shape_edge(geo, rect, rect.center() - Vec2::new(0.0, rect.height()));
        }
        match Self::input_side(kind, i) {
            Side::Top => Pos2::new(rect.center().x, rect.min.y),
            Side::TopAt(f) => Pos2::new(rect.min.x + rect.width() * f, rect.min.y),
            Side::Left => Pos2::new(rect.min.x, y_side),
            Side::Right => Pos2::new(rect.max.x, y_side),
            Side::Spread => {
                // the spread inputs share the top edge around the main input, which keeps the
                // centre: the first half on its left, the rest on its right
                let spread: Vec<usize> = (0..n.max(i + 1)).filter(|&k| matches!(Self::input_side(kind, k), Side::Spread)).collect();
                let k = spread.iter().position(|&s| s == i).unwrap_or(0);
                let m = spread.len();
                let left = m / 2;
                let step = 0.5 / ((m - left).max(left) as f32 + 1.0);
                let f = if k < left { 0.5 - (left - k) as f32 * step } else { 0.5 + (k - left + 1) as f32 * step };
                Pos2::new(rect.min.x + rect.width() * f, rect.min.y)
            }
        }
    }

    /// A free input (not a mask) is drawn as an arrow pointing at the node: its start. On the
    /// top edge it leans outward the further the input is from the middle; a Merge's A and B
    /// open in a V, A from the upper left, B from the upper right.
    fn input_stub(kind: &NodeKind, rect: Rect, i: usize, n: usize, z: f32) -> Pos2 {
        let ip = Self::input_pos(kind, rect, i, n, z);
        let dir = match (kind, Self::input_side(kind, i)) {
            (NodeKind::Merge | NodeKind::AddMix(_) | NodeKind::ZMerge(_), Side::Top | Side::TopAt(_)) => Vec2::new(if i == 0 { -0.6 } else { 0.6 }, -1.0).normalized(),
            (_, Side::Left) => Vec2::new(-1.0, 0.0),
            (_, Side::Right) => Vec2::new(1.0, 0.0),
            _ => Vec2::new((ip.x - rect.center().x) / (rect.width() * 0.5).max(1.0) * 0.6, -1.0).normalized(),
        };
        ip + dir * (50.0 * z).max(20.0f32.min(80.0 * z))
    }

    /// A wire's ends: on the line between the two nodes' centres, from the source's edge to the
    /// destination's edge (a Dot: its centre; a shape: its outline). The wires thus point at the middle of the nodes.
    fn wire_ends(sr: Rect, from: &NodeKind, r: Rect, to: &NodeKind) -> (Pos2, Pos2) {
        let end = |rect: Rect, kind: &NodeKind, toward: Pos2| match kind_geo(kind) {
            _ if *kind == NodeKind::Dot => rect.center(),
            Some(geo) => shape_edge(geo, rect, toward),
            None => Self::edge_toward(rect, toward),
        };
        (end(sr, from, r.center()), end(r, to, sr.center()))
    }

    /// Where the line from the centre of `rect` toward `p` crosses its edge (a mask wire goes
    /// from node to node along the line between their centres, as the usual standard).
    fn edge_toward(rect: Rect, p: Pos2) -> Pos2 {
        let c = rect.center();
        let d = p - c;
        if d.length_sq() < 1e-6 {
            return c;
        }
        let kx = if d.x.abs() > 1e-6 { rect.width() * 0.5 / d.x.abs() } else { f32::INFINITY };
        let ky = if d.y.abs() > 1e-6 { rect.height() * 0.5 / d.y.abs() } else { f32::INFINITY };
        c + d * kx.min(ky).min(1.0)
    }

    fn input_side(kind: &NodeKind, i: usize) -> Side {
        // standard: the mask input is always on the right, on all nodes
        let is_mask = kind.input_names().get(i) == Some(&"mask");
        match (kind, i) {
            _ if is_mask => Side::Right,
            // B (the main stream) in the middle, straight above the output: the tree stays
            // aligned; A beside it on the same edge
            (NodeKind::Merge | NodeKind::AddMix(_) | NodeKind::ZMerge(_), 0) => Side::TopAt(0.36),
            (NodeKind::Merge | NodeKind::AddMix(_) | NodeKind::ZMerge(_), 1) => Side::Top,
            (NodeKind::Merge | NodeKind::AddMix(_) | NodeKind::ZMerge(_), _) => Side::Right,
            (NodeKind::Grade | NodeKind::ColorGrade(_) | NodeKind::Glow(_) | NodeKind::Flare(_), 1) => Side::Right,
            (NodeKind::Cryptomatte { .. } | NodeKind::Roto { .. } | NodeKind::Ramp(_), 1) => Side::Right,
            (NodeKind::LobeLight, 1) => Side::Left,
            (NodeKind::LobeLight, 2) => Side::Right,
            (NodeKind::LobeRebuild, 1) => Side::Right,
            (_, 0) => Side::Top,
            _ => Side::Spread,
        }
    }

    fn output_pos(rect: Rect) -> Pos2 {
        Pos2::new(rect.center().x, rect.max.y)
    }

    /// A node's output: under it, on a shape's outline.
    fn output_of(kind: &NodeKind, rect: Rect) -> Pos2 {
        kind_geo(kind).map_or(Self::output_pos(rect), |geo| shape_edge(geo, rect, rect.center() + Vec2::new(0.0, rect.height())))
    }

    /// Zoom by `factor` keeping the screen point `anchor` fixed.
    fn zoom_at(&mut self, origin: Pos2, anchor: Pos2, factor: f32) {
        let g = self.to_graph(origin, anchor);
        self.zoom = (self.zoom * factor).clamp(ZOOM_MIN, ZOOM_MAX);
        self.pan = anchor - origin - g * self.zoom;
    }

    /// Frames the selection, or all nodes.
    fn frame(&mut self, engine: &Engine, view: Rect, all: bool) {
        let sel: Vec<usize> = if all { Vec::new() } else { self.selection.iter().copied().filter(|&s| engine.graph.get(s).is_some()).collect() };
        let ids: Vec<usize> = if sel.is_empty() { self.view_ids(engine) } else { sel };
        let mut b = Rect::NOTHING;
        for id in ids {
            if let Some(n) = engine.graph.get(id) {
                b = b.union(self.graph_rect(n));
            }
        }
        if !b.is_positive() {
            return;
        }
        let margin = 40.0;
        let zx = (view.width() - 2.0 * margin) / b.width().max(1.0);
        let zy = (view.height() - 2.0 * margin) / b.height().max(1.0);
        // a single node is not enlarged beyond 100 %
        let cap = if !all && !self.selection.is_empty() { 1.0 } else { 1.5 };
        self.zoom = zx.min(zy).clamp(ZOOM_MIN, cap);
        self.pan = view.center() - view.min - b.center().to_vec2() * self.zoom;
    }

    pub fn show(&mut self, ui: &mut egui::Ui, engine: &mut Engine, thumbs: &Thumbs) {
        self.node_h = if thumbs.enabled { NODE_H_THUMBS } else { NODE_H };
        self.thumbs_on = thumbs.enabled;
        self.viewed = engine.graph.viewed();
        // the group shown is still there (an undo, a deletion), new nodes go into it
        crate::groups_ui::settle_view(self, engine);
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        self.last_rect = rect;
        let painter = ui.painter_at(rect);
        let st = self.style.clone();
        let rgb = |c: [u8; 3]| Color32::from_rgb(c[0], c[1], c[2]);
        // the default background follows the theme (sunken, grid in line); a colour of one's own stays
        let themed = st.background == crate::prefs::GraphStyle::default().background;
        let pal = crate::gear_theme::look().pal;
        painter.rect_filled(rect, 0, if themed { pal.sunken } else { rgb(st.background) });
        // the inputs' arrows, handles and names on the background: the theme's `ink_muted` (`ink`
        // under the mouse) on the default background, light greys on a colour of one's own
        let soft = |g: u8| if themed { pal.ink_muted } else { Color32::from_gray(g) };
        let bright = if themed { pal.ink } else { Color32::WHITE };
        let origin = rect.min;
        // ADAM_TEST_GRAPH_ZOOM=z: the graph at that zoom around the selected node, once (captures)
        static GZ_DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if let Some(gz) = std::env::var("ADAM_TEST_GRAPH_ZOOM").ok().and_then(|v| v.parse::<f32>().ok()) {
            if ui.input(|i| i.time) > 9.0 && !GZ_DONE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                if let Some(n) = self.selected.and_then(|id| engine.graph.get(id)) {
                    let c = Vec2::new(n.pos[0] + NODE_W * 0.5, n.pos[1] + self.body_h(n) * 0.5);
                    self.zoom = gz;
                    self.pan = rect.size() * 0.5 - c * gz;
                }
            }
        }
        let z = self.zoom;
        let ids: Vec<usize> = self.view_ids(engine);
        let pointer = ui.input(|i| i.pointer.latest_pos());
        // mouse over the graph and over no window placed on top (preferences, menus…):
        // otherwise a window's wheel zoomed the graph behind
        let hovered = ui.rect_contains_pointer(rect);
        self.pointer_over |= hovered;
        // (the right button released while the left one still drags ends nothing: it cycles inputs)
        let released = ui.input(|i| i.pointer.any_released() && !i.pointer.primary_down());
        let alt = ui.input(|i| i.modifiers.alt);
        // the right button pressed while the left one drags: the next input of the node (nav.rs),
        // and no right-click menu until both buttons are up
        let rmb = hovered && ui.input(|i| i.pointer.button_pressed(PointerButton::Secondary) && i.pointer.primary_down());
        if rmb {
            self.nav.cycle_hold = true;
        } else if !ui.input(|i| i.pointer.any_down()) {
            self.nav.cycle_hold = false;
        }
        let cycle_hold = self.nav.cycle_hold;

        // wire dragged near the edge (or beyond): the graph scrolls that way; the closer
        // to the edge, the faster it goes
        let wiring = self.drag_from.is_some() || self.drag_input.is_some() || self.drag_head.is_some() || self.drag_tail.is_some();
        if !wiring {
            self.wire_start = None;
        } else if self.wire_start.is_none() {
            self.wire_start = pointer.map(|p| (p, false));
        }
        // active only once the mouse has left the start point (a wire grabbed near the
        // edge does not scroll right away)
        if let (Some((p0, armed)), Some(p)) = (self.wire_start, pointer) {
            if !armed && p.distance(p0) > self.style.autopan_arm {
                self.wire_start = Some((p0, true));
            }
        }
        if wiring && self.style.autopan_edge > 0.0 && self.wire_start.is_some_and(|w| w.1) {
            if let (Some(p), true) = (pointer, ui.input(|i| i.pointer.primary_down())) {
                let edge = self.style.autopan_edge.max(1.0);
                let push = |v: f32, lo: f32, hi: f32| -> f32 {
                    if v < lo + edge {
                        ((lo + edge - v) / edge).min(2.0)
                    } else if v > hi - edge {
                        -((v - (hi - edge)) / edge).min(2.0)
                    } else {
                        0.0
                    }
                };
                let d = Vec2::new(push(p.x, rect.min.x, rect.max.x), push(p.y, rect.min.y, rect.max.y));
                if d != Vec2::ZERO {
                    let dt = ui.input(|i| i.stable_dt).min(0.05);
                    self.pan += d * self.style.autopan_speed * dt;
                    ui.ctx().request_repaint();
                }
            }
        }

        // --- wheel / pinch zoom around the cursor ---
        if hovered {
            let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            // fast wheel: one notch ≈ ×1.5
            let factor = if scroll != 0.0 { (scroll * 0.0045).exp() } else { pinch };
            // mouse position sometimes unknown (detached window): this notch is ignored
            if let (true, Some(p)) = (factor != 1.0, pointer) {
                self.zoom_at(origin, p, factor);
            }
            // F frames the selection (Ctrl+F finds a node, below)
            if !text_field_focused(ui.ctx()) && ui.input(|i| keys::pressed(i, Act::FrameNodes)) {
                self.frame_pending = true;
            }
            // middle click (without drag): overview of the whole tree
            if ui.input(|i| i.pointer.button_clicked(PointerButton::Middle)) {
                self.frame_all_pending = true;
            }
            if ui.input(|i| keys::pressed(i, Act::GraphOneToOne)) {
                if let Some(p) = pointer {
                    self.zoom_at(origin, p, 1.0 / self.zoom);
                }
            }
        }
        // the panel only gets its final size after a few frames:
        // we reframe during the first 3 so that the whole graph is visible
        let sized = rect.width() > 400.0 && rect.height() > 150.0;
        if sized && self.frame_all_pending {
            self.frame(engine, rect, true);
            self.frame_all_pending = false;
        }
        if sized && (self.frame_pending || self.startup_frames > 0) {
            self.frame(engine, rect, false);
            self.frame_pending = false;
            self.startup_frames = self.startup_frames.saturating_sub(1);
        }
        // assistant guide: a new step frames its nodes, room left on the right for the bubble
        let guide_nodes = engine.guide.as_ref().filter(|g| g.rev != self.guide_rev).map(|g| (g.rev, g.current().map(|s| s.nodes.clone()).unwrap_or_default()));
        if let (true, Some((rev, nodes))) = (sized, guide_nodes) {
            self.guide_rev = rev;
            if !nodes.is_empty() {
                let keep = std::mem::replace(&mut self.selection, nodes.into_iter().collect());
                let view = Rect::from_min_max(rect.min, Pos2::new(rect.max.x - (rect.width() * 0.35).min(330.0), rect.max.y));
                self.frame(engine, view, false);
                self.selection = keep;
            }
        }
        let z = if (self.zoom - z).abs() > f32::EPSILON { self.zoom } else { z };

        // --- cutter: Y held, draw with left click, crossed wires are cut on release ---
        let typing_now = text_field_focused(ui.ctx());
        let cutting = !typing_now
            && (hovered || !self.cut_path.is_empty())
            && ui.input(|i| i.key_down(egui::Key::Y) && !i.modifiers.command && !i.modifiers.alt);
        if cutting {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            if let (true, Some(p)) = (ui.input(|i| i.pointer.primary_down()), pointer) {
                if self.cut_path.last().map(|l| l.distance(p) > 2.0).unwrap_or(true) {
                    self.cut_path.push(p);
                }
            }
        }
        // end of the path: button released or Y released
        let cut_done = !self.cut_path.is_empty() && (!cutting || !ui.input(|i| i.pointer.primary_down()));

        // --- node interactions ---
        let mut node_dragged = false;
        let mut group_move: Option<(usize, Vec2)> = None;
        let mut detach: Option<usize> = None;
        let shift = ui.input(|i| i.modifiers.shift);
        // creation menu open (Tab, right click): typing goes to its search, no shortcut
        // (the field only gets focus on the next frame: the 1st letter went out as a shortcut)
        let typing = text_field_focused(ui.ctx()) || self.search.is_some() || self.menu_pos.is_some() || self.nav.command.is_some();
        let mut hovered_input: Option<(usize, usize)> = None;
        // the wire is on a connection point itself (not only over the node)
        let mut on_point = false;
        // connection points: never too small to be seen and grabbed, but zoomed far out they
        // shrink with the nodes (a fixed 3 px left only dots to see, the nodes hidden)
        let handle = (HANDLE * st.pin_scale * z).max(3.0f32.min(NODE_H * z * 0.12));
        let (pan_now, zoom_now) = (self.pan, self.zoom);
        let note_scr = move |p: [f32; 2]| origin + pan_now + Vec2::new(p[0], p[1]) * zoom_now;
        let note_had_delete = self.notes.takes_delete();
        let node_boxes: Vec<(usize, Rect)> = ids.iter().filter_map(|&i| engine.graph.get(i).map(|n| (i, self.graph_rect(n)))).collect();
        if self.notes.interact(ui, engine, &note_scr, z, rect, &node_boxes) {
            self.selection.clear();
            self.selected = None;
        }
        for &id in &ids {
            let (r, n_in, kind) = {
                let Some(n) = engine.graph.get(id) else {
                    continue;
                };
                (self.rect_for(origin, n), n.kind.input_names().len(), n.kind.clone())
            };
            if !r.intersects(rect) || cutting {
                continue;
            }
            // (a shape is taken by its name too)
            let name = engine.graph.get(id).filter(|n| kind_geo(&n.kind).is_some()).and_then(|n| self.shape_name(&painter, n, r, bright)).map(|(at, _)| at);
            let resp_node = ui.interact(name.map_or(r, |at| r.union(at)), ui.id().with(("node", id)), Sense::click_and_drag());
            // hover: only what changed compared to a fresh node
            let resp_node = if resp_node.hovered() && !resp_node.dragged() {
                let changes = node_changes(engine, id);
                resp_node.on_hover_ui(|ui| {
                    if changes.is_empty() {
                        ui.weak(t("no change (default settings)"));
                    }
                    for c in &changes {
                        ui.label(c);
                    }
                })
            } else {
                resp_node
            };
            // right-click: node menu (links), on the selection if the node is in it; on a Read,
            // also compare it with another version
            if resp_node.secondary_clicked() && !cycle_hold && !self.selection.contains(&id) {
                self.selection = [id].into_iter().collect();
                self.selected = Some(id);
            }
            let is_read = matches!(kind, NodeKind::Read { .. });
            if !cycle_hold {
                resp_node.context_menu(|ui| {
                    crate::links_ui::node_menu(ui, self, engine, id);
                    crate::bookmarks::node_menu(ui, self, engine, id);
                    crate::panels::node_menu(ui, self, engine, id);
                    ui.separator();
                    crate::files_ui::node_menu(ui, self, engine, id);
                    ui.separator();
                    crate::guide_ui::menu_button(ui, "Node layout", |ui| {
                        if let Some(c) = layout::layout_menu(ui) {
                            self.cmd = Some(GraphCmd::Layout(c));
                        }
                    });
                    ui.separator();
                    self.nav_node_menu(ui, engine, id);
                    if is_read {
                        ui.separator();
                        if let Some(p) = crate::compare::read_menu(ui, engine, id) {
                            self.compare_request = Some((id, p));
                        }
                    }
                });
            }
            if resp_node.drag_started_by(PointerButton::Primary) && !alt && !self.selection.contains(&id) {
                if !shift {
                    self.selection.clear();
                }
                self.selection.insert(id);
            }
            // Shift+drag = the node and everything depending on it (below),
            // Ctrl+drag = the node and everything feeding it (above)
            if resp_node.drag_started_by(PointerButton::Primary) && !alt {
                let (sh, ct) = ui.input(|i| (i.modifiers.shift, i.modifiers.command));
                self.drag_group = if sh || ct { Self::linked_nodes(engine, id, sh) } else { Vec::new() };
            }
            // Alt+drag: duplicates the node (or the selection that
            // contains it); the copies, selected, follow the mouse
            if resp_node.drag_started_by(PointerButton::Primary) && alt {
                let src: Vec<usize> = if self.selection.contains(&id) { self.selection.iter().copied().collect() } else { vec![id] };
                let at = src.iter().filter_map(|&i| engine.graph.get(i).map(|n| n.pos)).fold([f32::MAX, f32::MAX], |a, p| [a[0].min(p[0]), a[1].min(p[1])]);
                if let Some(created) = engine.graph.copy_nodes(&src).and_then(|t| engine.graph.paste_nodes(&t, at, None)) {
                    self.selection = created.iter().copied().collect();
                    self.selected = src.iter().position(|&i| i == id).and_then(|k| created.get(k).copied()).or(created.first().copied());
                    self.drag_group = created;
                    self.dup_drag = true;
                }
            }
            if resp_node.drag_started_by(PointerButton::Primary) {
                self.shake_turns.clear();
                self.shake_dir = 0.0;
                self.shaken = false;
            }
            if resp_node.dragged_by(PointerButton::Primary) && (!alt || self.dup_drag) {
                group_move = Some((id, resp_node.drag_delta() / z));
                // shake: 4 quick direction changes (< 0.6 s) detach the node
                let dx = resp_node.drag_delta().x;
                if dx.abs() > 3.0 {
                    let dir = dx.signum();
                    if self.shake_dir != 0.0 && dir != self.shake_dir {
                        let now = ui.input(|i| i.time);
                        self.shake_turns.push(now);
                        self.shake_turns.retain(|t| now - t < 0.6);
                        if self.shake_turns.len() >= 4 && !self.shaken && self.selection.len() <= 1 && !self.dup_drag {
                            self.shaken = true;
                            detach = Some(id);
                        }
                    }
                    self.shake_dir = dir;
                }
                node_dragged = true;
                if self.selection.len() <= 1 && !self.dup_drag {
                    self.dragging_node = Some(id);
                }
            }
            if resp_node.drag_stopped() && self.dragging_node == Some(id) {
                self.drop_node = Some(id);
                self.dragging_node = None;
            }
            if resp_node.dragged_by(PointerButton::Middle) || (resp_node.dragged_by(PointerButton::Primary) && alt && !self.dup_drag) {
                self.pan += resp_node.drag_delta();
                node_dragged = true;
            }
            // double click on a thumbnail (as on any node: a single click only
            // selects): color → the node's image; mask → its alpha.
            // For a Grade / Merge, the mask is the connected node.
            if resp_node.double_clicked() && !shift && self.style.double_click_views {
                if let Some(p) = resp_node.interact_pointer_pos() {
                    if let Some(&(_, _, is_mask)) = self.thumb_hits.iter().find(|(n, r, _)| *n == id && r.contains(p)) {
                        let target = if is_mask {
                            engine.graph.get(id).and_then(|n| match n.kind {
                                NodeKind::Grade | NodeKind::GradeClassic(_) | NodeKind::Invert(_) | NodeKind::Saturation(_) | NodeKind::Clamp(_) | NodeKind::HueShift(_) | NodeKind::Noise(_) | NodeKind::Grid(_) | NodeKind::ColorGrade(_) | NodeKind::Glow(_) | NodeKind::Flare(_) | NodeKind::Ocio(_) => {
                                    n.inputs.get(1).copied().flatten()
                                }
                                NodeKind::Merge | NodeKind::AddMix(_) | NodeKind::ZMerge(_) => n.inputs.get(2).copied().flatten(),
                                NodeKind::Caustics(_) | NodeKind::Decal(_) | NodeKind::Texture(_) => n.inputs.get(3).copied().flatten(),
                                NodeKind::Keyer(_) | NodeKind::Sharpen(_) | NodeKind::Median(_) | NodeKind::MaskEdge(_) | NodeKind::TemporalSmooth(_) => n.inputs.get(1).copied().flatten(),
                                NodeKind::Dissolve(_) => n.inputs.get(2).copied().flatten(),
                                NodeKind::Text(_) => n.inputs.get(1).copied().flatten(),
                                NodeKind::Kernel(_) => n.kind.input_names().iter().position(|s| *s == "mask").and_then(|k| n.inputs.get(k).copied().flatten()),
                                _ => Some(id),
                            })
                        } else {
                            Some(id)
                        };
                        if let Some(t) = target {
                            self.view_request = Some((t, is_mask));
                        }
                    }
                }
            }
            // Alt + click on a RotoPaint: "paint only" in the viewer and the thumbnail;
            // same gesture to go back
            // Ctrl + Alt + click: the node's properties in a floating window (panels.rs)
            let ctrl_click = ui.input(|i| i.modifiers.command);
            if resp_node.clicked() && alt && ctrl_click {
                self.float_request = Some(id);
            }
            if resp_node.clicked() && alt && !ctrl_click && matches!(kind, NodeKind::RotoPaint { .. }) {
                engine.paint_only = if engine.paint_only == Some(id) { None } else { Some(id) };
            }
            // Ctrl+click: the node's upstream highlighted; Ctrl+Shift+click: selected (nav.rs)
            let ctrl_node_click = resp_node.clicked() && ui.input(|i| i.modifiers.command && !i.modifiers.alt);
            if ctrl_node_click {
                self.upstream_click(engine, id, shift);
            } else if resp_node.clicked() {
                if shift {
                    if !self.selection.remove(&id) {
                        self.selection.insert(id);
                    }
                } else {
                    self.selection.clear();
                    self.selection.insert(id);
                }
                self.selected = if self.selection.contains(&id) { Some(id) } else { self.selection.iter().next().copied() };
            }
            if resp_node.drag_started_by(PointerButton::Primary) && !alt {
                self.selected = Some(id);
            }
            if resp_node.double_clicked() {
                if self.style.double_click_views {
                    if !engine.graph.set_viewed(Some(id)) {
                        self.notice = Some(fill(t("Input {} locked (right-click to unlock)"), &[&(engine.graph.viewer_active + 1)]));
                    }
                } else if !shift {
                    // the viewer keeps its inputs (1 to 4 change them): the node alone, framed
                    self.selection.clear();
                    self.selection.insert(id);
                    self.selected = Some(id);
                    self.frame_pending = true;
                }
            }
            // a Dot is smaller than the handles: they stay outside its body (otherwise
            // dragging pulls a wire instead of moving the Dot)
            let is_dot = kind == NodeKind::Dot;
            let out = if is_dot { Pos2::new(r.center().x, r.max.y + handle * 1.2) } else { Self::output_of(&kind, r) };
            let mut out_rect = Rect::from_center_size(out, Vec2::splat(if is_dot { handle * 2.0 } else { (handle * 3.0).max(2.0 * GRAB) }));
            if !is_dot {
                out_rect.min.y = out_rect.min.y.max(r.max.y - handle * 0.5);
            }
            let resp_out = ui.interact(out_rect, ui.id().with(("out", id)), Sense::drag());
            if resp_out.drag_started_by(PointerButton::Primary) {
                self.drag_from = Some(id);
            }
            let dot_free = is_dot && engine.graph.get(id).is_some_and(|n| n.inputs.first().copied().flatten().is_none());
            // each input's grab shape: its free arrow (a segment) or its point
            let free = |i: usize| !is_dot && kind.input_names().get(i) != Some(&"mask") && engine.graph.get(id).is_some_and(|n| n.inputs.get(i).copied().flatten().is_none());
            let shape = |i: usize| {
                let ip = Self::input_pos(&kind, r, i, n_in, z);
                if free(i) {
                    (Self::input_stub(&kind, r, i, n_in, z), ip)
                } else {
                    (ip, ip)
                }
            };
            for i in 0..n_in {
                let ip = if is_dot { Pos2::new(r.center().x, r.min.y - handle * 1.2) } else { Self::input_pos(&kind, r, i, n_in, z) };
                let pin = if dot_free {
                    // Dot without input: the whole small wire above can be grabbed
                    let len = dot_stub(z);
                    Rect::from_min_max(Pos2::new(r.center().x - handle * 1.5, r.min.y - len - handle), Pos2::new(r.center().x + handle * 1.5, r.min.y - handle * 0.3))
                } else if is_dot {
                    Rect::from_center_size(ip, Vec2::splat(handle * 2.0))
                } else {
                    // a free input's whole arrow, a connected one's point, with some margin
                    let (a, b) = shape(i);
                    let mut g = Rect::from_two_pos(a, b).expand(GRAB.max(handle * 1.5));
                    // the margin stays outside the node: a press on the node still moves it
                    let edge = handle * 0.5;
                    match Self::input_side(&kind, i) {
                        Side::Left => g.max.x = g.max.x.min(r.min.x + edge),
                        Side::Right => g.min.x = g.min.x.max(r.max.x - edge),
                        _ => g.max.y = g.max.y.min(r.min.y + edge),
                    }
                    g
                };
                let resp_in = ui.interact(pin, ui.id().with(("in", id, i)), Sense::drag());
                if resp_in.drag_started_by(PointerButton::Primary) {
                    // the margins of close inputs overlap (a Merge's V): the nearest one is taken
                    let at = ui.input(|inp| inp.pointer.press_origin()).unwrap_or(ip);
                    let k = if is_dot {
                        i
                    } else {
                        (0..n_in).map(|k| (k, { let (a, b) = shape(k); seg_dist(at, a, b) })).min_by(|x, y| x.1.total_cmp(&y.1)).map_or(i, |m| m.0)
                    };
                    self.drag_input = Some((id, k));
                }
            }
            if let Some(p) = pointer {
                for i in 0..n_in {
                    let ip = Self::input_pos(&kind, r, i, n_in, z);
                    if Rect::from_center_size(ip, Vec2::splat(handle * 4.0)).contains(p) {
                        hovered_input = Some((id, i));
                        on_point = true;
                    }
                }
            }
        }
        // wire being dragged (from an output or by its end): no need to aim at the point,
        // being over the node is enough; the input closest to the mouse is taken
        if hovered_input.is_none() && (self.drag_from.is_some() || self.drag_head.is_some()) {
            let src = self.drag_from.or(self.drag_head.map(|h| h.2));
            if let Some(p) = pointer {
                let target = ids.iter().copied().filter(|&i| Some(i) != src).find(|&i| engine.graph.get(i).is_some_and(|n| !n.kind.input_names().is_empty() && self.rect_for(origin, n).expand(6.0).contains(p)));
                if let Some(tid) = target {
                    if let Some(n) = engine.graph.get(tid) {
                        let r = self.rect_for(origin, n);
                        let n_in = n.kind.input_names().len();
                        hovered_input = (0..n_in)
                            .map(|k| (k, Self::input_pos(&n.kind, r, k, n_in, z).distance(p)))
                            .min_by(|a, b| a.1.total_cmp(&b.1))
                            .map(|(k, _)| (tid, k));
                    }
                }
            }
        }
        // rule: the output of a mask node only goes to a mask input, wherever the wire is
        // dropped on the node (if it has one). Except on another mask node (Roto, Cryptomatte…):
        // there the targeted input is connected (the main one is the base the mask completes)
        // (Dropped on a Merge's A or B point itself, a matte stays there: two mattes merged into
        // one alpha; it went to the mask, the second taking it from the first.)
        if let Some((tid, ti)) = hovered_input {
            let src = self.drag_from.or(self.drag_head.map(|h| h.2));
            let onto_mask_node = engine.graph.get(tid).is_some_and(|n| is_mask_kind(&n.kind));
            let aimed_at_a_or_b = on_point && engine.graph.get(tid).is_some_and(|n| merges_a_or_b(&n.kind, ti));
            if !onto_mask_node && !aimed_at_a_or_b && src.and_then(|s| engine.graph.get(s)).is_some_and(|n| pure_mask(&n.kind)) {
                if let Some(ms) = engine.graph.get(tid).and_then(|n| n.kind.input_names().iter().position(|x| *x == "mask")) {
                    hovered_input = Some((tid, ms));
                }
            }
        }
        // right click while the wire is dragged over a node: its next input (nav.rs)
        if self.drag_from.is_some() || self.drag_head.is_some() {
            hovered_input = self.cycle_wire_input(engine, hovered_input, rmb);
        }
        // shaken node: its neighbors reconnect to each other, it becomes free
        if let Some(d) = detach {
            let up = engine.graph.get(d).and_then(|n| n.inputs.get(n.kind.main_input()).copied().flatten());
            for o in engine.graph.ids().collect::<Vec<_>>() {
                if let Some(on) = engine.graph.get_mut(o) {
                    let main = on.kind.main_input();
                    for (k, inp) in on.inputs.iter_mut().enumerate() {
                        if *inp == Some(d) {
                            // main input: the stream is rejoined; mask / A / albedo: disconnected
                            *inp = if k == main { up } else { None };
                        }
                    }
                }
            }
            if let Some(n) = engine.graph.get_mut(d) {
                n.inputs.iter_mut().for_each(|i| *i = None);
            }
            self.dragging_node = Some(d);
        }
        if let Some((root, d)) = group_move {
            let mut movers: Vec<usize> = if !self.drag_group.is_empty() {
                self.drag_group.clone()
            } else if self.selection.contains(&root) {
                self.selection.iter().copied().collect()
            } else {
                vec![root]
            };
            // a node locked by someone else does not move
            movers.retain(|m| !self.locked.contains_key(m));
            // positions without snapping, then live grid snapping:
            // the held node snaps to a line when close enough, the whole selection
            // follows the same offset
            for &m in &movers {
                if let Some(n) = engine.graph.get(m) {
                    let raw = self.drag_raw.entry(m).or_insert(n.pos);
                    raw[0] += d.x;
                    raw[1] += d.y;
                }
            }
            let mut off = [0.0f32; 2];
            let tol = self.style.snap_strength / z.max(1e-3);
            if self.snap_drag && tol > 0.0 {
                if let (Some(raw), Some(n)) = (self.drag_raw.get(&root), engine.graph.get(root)) {
                    const G: f32 = 50.0;
                    // reference points: horizontal center and top of the node (center for a Dot)
                    let (ax, ay) = if n.kind == NodeKind::Dot { (raw[0], raw[1]) } else { (raw[0] + NODE_W * 0.5, raw[1]) };
                    // the nodes wired to the held one (not moving with it): their centre first, so
                    // a wire becomes straight (the wires run between the nodes' centres) even when
                    // they are off the grid; a stronger pull than the grid's
                    let cy = ay + if n.kind == NodeKind::Dot { 0.0 } else { self.body_h(n) * 0.5 };
                    let wired: Vec<[f32; 2]> = self
                        .view_ids(engine)
                        .into_iter()
                        .filter(|o| !movers.contains(o))
                        .filter_map(|o| engine.graph.get(o).map(|on| (o, on)))
                        .filter(|(o, on)| n.inputs.contains(&Some(*o)) || on.inputs.contains(&Some(root)))
                        .map(|(_, on)| if on.kind == NodeKind::Dot { on.pos } else { [on.pos[0] + NODE_W * 0.5, on.pos[1] + self.body_h(on) * 0.5] })
                        .collect();
                    let pull = tol * 2.5;
                    for (k, (a, c)) in [(ax, ax), (ay, cy)].into_iter().enumerate() {
                        let near = wired.iter().map(|w| w[k] - c).filter(|d| d.abs() < pull).min_by(|p, q| p.abs().total_cmp(&q.abs()));
                        if let Some(d) = near {
                            off[k] = d;
                            continue;
                        }
                        let g = (a / G).round() * G;
                        if (g - a).abs() < tol {
                            off[k] = g - a;
                        }
                    }
                }
            }
            for m in movers {
                if let (Some(raw), Some(n)) = (self.drag_raw.get(&m).copied(), engine.graph.get_mut(m)) {
                    n.pos = [raw[0] + off[0], raw[1] + off[1]];
                }
                if !self.moved.contains(&m) {
                    self.moved.push(m);
                }
            }
        }
        if released {
            self.drag_group.clear();
            self.dup_drag = false;
        }
        if released {
            self.drag_raw.clear();
            self.moved.clear();
        }
        // end of an input drag: dropped on another node = connect that node; elsewhere, nothing
        // changes (a single click on a node must never disconnect: to cut, use Y)
        if let (Some((to, slot)), true) = (self.drag_input, released) {
            let target = pointer.and_then(|p| {
                ids.iter()
                    .copied()
                    .filter(|&i| i != to)
                    .find(|&i| engine.graph.get(i).map(|n| self.rect_for(origin, n).expand(4.0).contains(p)).unwrap_or(false))
            });
            // "mask" point of a mask node (Ramp, Roto, Cryptomatte…) dropped on a node that has
            // a mask input (and is not itself a mask): it is the mask's output that gets
            // connected to that mask; on another mask node, the masks are combined (as before)
            let from_mask_pin = engine.graph.get(to).is_some_and(|n| is_mask_kind(&n.kind) && n.kind.input_names().get(slot) == Some(&"mask"));
            let target_mask = target.and_then(|t| {
                let n = engine.graph.get(t)?;
                if is_mask_kind(&n.kind) {
                    return None;
                }
                n.kind.input_names().iter().position(|x| *x == "mask").map(|k| (t, k))
            });
            // (non-mask) input of a node dragged onto a pure mask: the mask goes to the node's mask
            let to_mask_slot = engine.graph.get(to).and_then(|n| n.kind.input_names().iter().position(|x| *x == "mask"));
            // (not for a mask node: its main input takes the mask as base; nor for a Merge's A or
            // B, the input grabbed: the matte is merged)
            let onto_pure_mask = target.and_then(|t| engine.graph.get(t)).is_some_and(|n| pure_mask(&n.kind))
                && !engine.graph.get(to).is_some_and(|n| is_mask_kind(&n.kind) || merges_a_or_b(&n.kind, slot));
            if let (true, Some((t, k))) = (from_mask_pin, target_mask) {
                self.notice = connect_or_say(&mut engine.graph, to, t, k).or(self.notice.take());
            } else if let (true, Some(ms), Some(src)) = (onto_pure_mask && !from_mask_pin, to_mask_slot, target) {
                self.notice = connect_or_say(&mut engine.graph, src, to, ms).or(self.notice.take());
            } else if let Some(src) = target {
                self.notice = connect_or_say(&mut engine.graph, src, to, slot).or(self.notice.take());
            } else if let Some(p) = pointer.filter(|p| !ids.iter().any(|&i| engine.graph.get(i).is_some_and(|n| self.rect_for(origin, n).expand(4.0).contains(*p)))) {
                // dropped in empty space: node list; the new one is inserted on this input
                // (it takes over what was connected there)
                let before = engine.graph.get(to).and_then(|n| n.inputs.get(slot).copied().flatten());
                self.selected = before;
                self.selection = before.into_iter().collect();
                self.link_to = Some((to, slot));
                self.search = Some((p, String::new(), 0, true));
            }
            self.drag_input = None;
        }
        // wire end dropped: the connection moves to the target node (its targeted input, otherwise
        // the main input); in empty space, disconnected
        if let (Some((to, slot, src)), true) = (self.drag_head, released) {
            let target = hovered_input.map(|(n, k)| (n, k)).or_else(|| {
                pointer.and_then(|p| {
                    ids.iter()
                        .copied()
                        .filter(|&i| i != src)
                        .find(|&i| engine.graph.get(i).map(|n| self.rect_for(origin, n).expand(4.0).contains(p)).unwrap_or(false))
                        .and_then(|i| engine.graph.get(i).filter(|n| !n.kind.input_names().is_empty()).map(|n| (i, n.kind.main_input())))
                })
            });
            match target {
                Some((n, k)) if (n, k) != (to, slot) && n != src => {
                    // refused (a loop): the wire is back where it was, and the reason is said
                    if !move_wire_head(&mut engine.graph, (to, slot), src, (n, k)) {
                        self.notice = Some(t("That would make a loop: the wire stays where it was").into());
                    }
                }
                Some(_) => {}
                None => disconnect(&mut engine.graph, to, slot),
            }
            self.drag_head = None;
            self.acted = true;
        }
        // wire start dropped: the node under the mouse feeds the input instead; in empty space,
        // disconnected
        if let (Some((to, slot, src)), true) = (self.drag_tail, released) {
            let target = pointer.and_then(|p| ids.iter().copied().find(|&i| engine.graph.get(i).is_some_and(|n| self.rect_for(origin, n).expand(4.0).contains(p))));
            match target {
                Some(n) if n == src || n == to => {}
                Some(n) => self.notice = connect_or_say(&mut engine.graph, n, to, slot).or(self.notice.take()),
                None => disconnect(&mut engine.graph, to, slot),
            }
            self.drag_tail = None;
            self.acted = true;
        }
        // end of wire drag
        if self.drag_from.is_some() && released {
            if let (Some(from), Some((to, slot))) = (self.drag_from, hovered_input) {
                self.notice = connect_or_say(&mut engine.graph, from, to, slot).or(self.notice.take());
            } else if let (Some(from), Some(p)) = (self.drag_from, pointer.filter(|p| !ids.iter().any(|&i| engine.graph.get(i).is_some_and(|n| self.rect_for(origin, n).expand(4.0).contains(*p))))) {
                // dropped in empty space: node list, the new one connected after this node
                self.selected = Some(from);
                self.selection = [from].into_iter().collect();
                self.link_to = None;
                self.search = Some((p, String::new(), 0, true));
            }
            self.drag_from = None;
        }
        // view panning: middle click, or Alt+left click
        if (resp.dragged_by(PointerButton::Middle) || (resp.dragged_by(PointerButton::Primary) && alt)) && !node_dragged && self.drag_from.is_none() {
            self.pan += resp.drag_delta();
        }
        // selection rectangle: left click dragged on the background (Shift = add)
        let busy = node_dragged || self.drag_from.is_some() || self.drag_input.is_some() || self.drag_head.is_some() || self.drag_tail.is_some() || cutting || !self.cut_path.is_empty();
        if resp.drag_started_by(PointerButton::Primary) && !alt && !busy {
            self.marquee = ui.input(|i| i.pointer.press_origin());
        }
        if let (Some(a), Some(p)) = (self.marquee, pointer) {
            let sel_rect = Rect::from_two_pos(a, p);
            painter.rect_filled(sel_rect, 0, Color32::from_rgba_unmultiplied(90, 160, 255, 25));
            painter.rect_stroke(sel_rect, 0, Stroke::new(1.0, Color32::from_rgb(90, 160, 255)), StrokeKind::Inside);
            if !ui.input(|i| i.pointer.primary_down()) {
                if !shift {
                    self.selection.clear();
                }
                for &id in &ids {
                    if let Some(n) = engine.graph.get(id) {
                        if sel_rect.intersects(self.rect_for(origin, n)) {
                            self.selection.insert(id);
                        }
                    }
                }
                self.selected = self.selection.iter().copied().max();
                self.marquee = None;
            }
        }
        // Ctrl+click on a wire: inserts a Dot at that spot (handled when drawing the wires)
        let ctrl_click = if resp.clicked() && ui.input(|i| i.modifiers.command) { resp.interact_pointer_pos() } else { None };
        if resp.clicked() {
            self.notes.deselect();
        }
        if resp.clicked() && ctrl_click.is_none() {
            if !shift {
                self.selected = None;
                self.selection.clear();
            }
            self.menu_pos = None;
        }
        if resp.secondary_clicked() && !cycle_hold {
            // right click: the add list (with search) at the cursor, instead of the Tab one
            if let Some(p) = resp.interact_pointer_pos() {
                self.search = Some((p, String::new(), 0, true));
            }
            self.menu_pos = None;
        } else if resp.clicked() || resp.drag_started() {
            self.search = None;
        }
        // double click on the empty canvas: the same add list (the node editors' habit)
        if resp.double_clicked() && !shift && ctrl_click.is_none() && self.drag_from.is_none() && self.marquee.is_none() {
            if let Some(p) = resp.interact_pointer_pos() {
                self.search = Some((p, String::new(), 0, true));
                self.menu_pos = None;
            }
        }

        // --- shortcuts (and menu commands) ---
        let mut cmd = self.cmd.take();
        self.sync_sel_order(&engine.graph);
        // node creation shortcut (preferences), like Tab: connected below the selection
        if cmd.is_none() && !typing && hovered && !self.paint_keys && self.search.is_none() {
            let hit = self.node_keys.iter().find(|(_, k)| crate::shortcuts::Combo::parse(k).is_some_and(|c| ui.input(|i| c.pressed(i))));
            if let Some((name, _)) = hit {
                let found = node_catalog(engine).into_iter().find(|(n, _)| n == name);
                match (found, self.selected, pointer) {
                    // without selection: placed under the mouse
                    (Some((_, kind)), None, Some(at)) => self.create_node(engine, origin, kind, at, false),
                    (Some((n, _)), _, _) => cmd = Some(GraphCmd::Add(n)),
                    // the name of an add-on's task whose program has not said its tasks yet
                    (None, _, _) => self.notice = not_yet(ui.ctx(), name).or(self.notice.take()),
                }
            } else if let Some((name, how)) = ui.input(|i| layout::node_key_variant(&self.node_keys, i)) {
                // Shift added: a new branch of the selected node; Ctrl added: in its place
                match node_catalog(engine).into_iter().find(|(n, _)| *n == name) {
                    Some((_, kind)) => self.create_as(engine, origin, kind, how, pointer.unwrap_or(rect.center())),
                    None => self.notice = not_yet(ui.ctx(), &name).or(self.notice.take()),
                }
            }
        }
        let mut import: Vec<std::path::PathBuf> = Vec::new();
        let (mut m_copy, mut m_cut, mut m_delete, mut m_all) = (false, false, false, false);
        let mut marks_cmd = None;
        match cmd {
            Some(GraphCmd::Import(v)) => import = v,
            Some(GraphCmd::Add(name)) => {
                if let Some((_, kind)) = node_catalog(engine).into_iter().find(|(n, _)| *n == name) {
                    let below = self.selected.is_some();
                    let at = self.menu_place(engine, origin, rect);
                    self.create_node(engine, origin, kind, at, below);
                }
            }
            Some(GraphCmd::Copy) => m_copy = true,
            Some(GraphCmd::Cut) => m_cut = true,
            Some(GraphCmd::Paste) => self.paste_pending = 10,
            Some(GraphCmd::Delete) => m_delete = true,
            Some(GraphCmd::SelectAll) => m_all = true,
            Some(GraphCmd::Align(a)) => self.align_nodes(engine, a),
            Some(GraphCmd::AddBackdrop) => self.add_backdrop(engine, self.to_graph(origin, rect.center())),
            Some(GraphCmd::AddNote) => {
                let c = self.to_graph(origin, rect.center());
                engine.graph.notes.push(adam_engine::StickyNote { pos: [c.x - 130.0, c.y - 80.0], group: self.open_group(), ..Default::default() });
                self.notes.sel = Some(engine.graph.notes.len() - 1);
                self.acted = true;
            }
            Some(GraphCmd::SnapGrid(all)) => {
                let ids: Vec<usize> = if all || self.selection.len() < 2 { self.view_ids(engine) } else { self.selection.iter().copied().collect() };
                self.snap_to_grid(engine, &ids);
                self.notice = Some(fill(t("{} node(s) aligned to the grid"), &[&ids.len()]));
            }
            Some(GraphCmd::Toolset(ts)) => {
                let at = self.to_graph(origin, self.menu_place(engine, origin, rect));
                let prev = self.selected;
                let new = self.insert_toolset(engine, &ts, [at.x, at.y]);
                self.put_under(engine, prev, &new);
            }
            Some(GraphCmd::SaveToolset) => {
                let mut ids: Vec<usize> = self.selection.iter().copied().chain(self.selected).collect();
                ids.sort_unstable();
                ids.dedup();
                if ids.is_empty() {
                    self.notice = Some(t("Select the nodes to save as a toolset first").into());
                } else {
                    let name = self.selected.and_then(|s| engine.graph.get(s)).map(|n| n.name.clone()).unwrap_or_default();
                    self.toolset_win = Some(ToolsetWin::Save { name, ids, error: String::new() });
                }
            }
            Some(GraphCmd::ManageToolsets) => self.toolset_win = Some(ToolsetWin::Manage { editing: None, error: String::new() }),
            Some(GraphCmd::Nav(c)) => self.nav_command(engine, c, pointer.filter(|p| rect.contains(*p)).unwrap_or(rect.center())),
            Some(GraphCmd::Layout(c)) => self.run_layout(engine, c),
            Some(GraphCmd::Marks(m)) => marks_cmd = Some(m),
            Some(GraphCmd::Group(c)) => {
                // (only a gizmo is placed there: the other actions are about nodes already there)
                let at = self.to_graph(origin, self.menu_place(engine, origin, rect));
                let ctx = ui.ctx().clone();
                crate::groups_ui::command(self, &ctx, engine, c, [at.x, at.y]);
            }
            None => {}
        }
        // Shift+N: new note, where the mouse is
        // C: color palette of the selected nodes, under the mouse
        if !typing && hovered && !self.selection.is_empty() && ui.input(|i| keys::pressed(i, Act::NodeColour)) {
            self.color_menu = pointer;
        }
        if let Some(at) = self.color_menu {
            const PALETTE: [[u8; 3]; 24] = [
                [196, 64, 64], [214, 110, 50], [196, 160, 40], [150, 170, 50], [70, 150, 70], [50, 140, 120],
                [50, 130, 160], [60, 100, 180], [90, 80, 170], [130, 70, 160], [170, 70, 130], [120, 120, 120],
                [235, 140, 140], [240, 180, 120], [240, 220, 130], [200, 220, 130], [150, 210, 150], [140, 210, 200],
                [140, 190, 230], [150, 160, 230], [180, 160, 230], [210, 160, 220], [230, 170, 200], [200, 200, 200],
            ];
            let mut chosen: Option<Option<[u8; 3]>> = None;
            let first = self.selected.or(self.selection.iter().next().copied()).and_then(|s| engine.graph.get(s)).and_then(|n| n.color);
            let mut custom = first.unwrap_or([128, 128, 128]);
            let inner = egui::Area::new(ui.id().with("node_colors")).fixed_pos(at).order(egui::Order::Foreground).show(ui.ctx(), |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    crate::guide_ui::label(ui, "Node colour");
                    egui::Grid::new("node_col_grid").spacing([3.0, 3.0]).show(ui, |ui| {
                        for (k, c) in PALETTE.iter().enumerate() {
                            let (r, resp) = ui.allocate_exact_size(Vec2::splat(20.0), Sense::click());
                            ui.painter().rect_filled(r, 3.0, Color32::from_rgb(c[0], c[1], c[2]));
                            if resp.hovered() {
                                ui.painter().rect_stroke(r, 3.0, Stroke::new(1.5, Color32::WHITE), egui::StrokeKind::Outside);
                            }
                            if resp.clicked() {
                                chosen = Some(Some(*c));
                            }
                            if k % 6 == 5 {
                                ui.end_row();
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        if ui.color_edit_button_srgb(&mut custom).changed() {
                            chosen = Some(Some(custom));
                        }
                        if crate::guide_ui::button(ui, "Default").clicked() {
                            chosen = Some(None);
                        }
                    });
                });
            });
            if let Some(c) = chosen {
                for &s in self.selection.iter() {
                    if let Some(n) = engine.graph.get_mut(s) {
                        n.color = c;
                    }
                }
                self.acted = true;
            }
            // closing: Esc, or click outside the palette (the free picker is a separate popup)
            let outside = ui.input(|i| i.pointer.any_pressed() && i.pointer.interact_pos().is_some_and(|p| !inner.response.rect.contains(p)));
            if ui.input(|i| i.key_pressed(egui::Key::Escape)) || (outside && !egui::Popup::is_any_open(ui.ctx())) || matches!(chosen, Some(_)) && !egui::Popup::is_any_open(ui.ctx()) {
                self.color_menu = None;
            }
        }
        if !typing && hovered && ui.input(|i| keys::pressed(i, Act::Backdrop)) {
            self.add_backdrop(engine, self.to_graph(origin, pointer.unwrap_or(rect.center())));
        }
        if !typing && hovered && ui.input(|i| keys::pressed(i, Act::Note)) {
            let c = self.to_graph(origin, pointer.unwrap_or(rect.center()));
            engine.graph.notes.push(adam_engine::StickyNote { pos: [c.x, c.y], group: self.open_group(), ..Default::default() });
            self.notes.sel = Some(engine.graph.notes.len() - 1);
            self.acted = true;
        }
        // Ctrl+Alt (+ arrows, C, R; + Shift+H / V): align / distribute the selection
        if !typing && hovered {
            let a = ui.input(align_shortcut);
            if let Some(a) = a {
                self.align_nodes(engine, a);
            }
        }
        // "\": snap the selection to the grid (everything, without selection or with Shift)
        if !typing && hovered && ui.input(|i| keys::pressed(i, Act::SnapToGrid)) {
            let all = ui.input(|i| i.modifiers.shift) || self.selection.len() < 2;
            let ids: Vec<usize> = if all { self.view_ids(engine) } else { self.selection.iter().copied().collect() };
            self.snap_to_grid(engine, &ids);
            self.notice = Some(fill(t("{} node(s) aligned to the grid"), &[&ids.len()]));
        }
        if m_all || (!typing && hovered && ui.input(|i| keys::pressed(i, Act::SelectAll))) {
            self.selection = self.view_ids(engine).into_iter().collect();
        }
        let targets: Vec<usize> =
            if self.selection.is_empty() { self.selected.into_iter().collect() } else { self.selection.iter().copied().collect() };
        // Ctrl+Shift+B, J, Ctrl / Shift + F7 to F10, Alt / Ctrl + digit (bookmarks.rs)
        self.handle_bookmark_keys(ui, engine, rect, hovered, typing, &targets, marks_cmd);
        // Delete erases nodes only with the mouse over the graph (over the image, it erases Roto points)
        if m_delete || (!typing && hovered && !note_had_delete && ui.input(|i| keys::pressed(i, Act::DeleteNodes))) {
            for id in &targets {
                engine.graph.remove_healing(*id);
                if self.viewed == Some(*id) {
                    self.viewed = None;
                }
            }
            self.selection.clear();
            self.selected = None;
        }
        // file versions and cameras, search and replace in paths, UDIM import, Ctrl+Alt+V paste
        // values (before the paste below: it takes its Paste event), expression arrows
        let files_at = self.to_graph(origin, pointer.filter(|p| rect.contains(*p)).unwrap_or(rect.center()));
        crate::files_ui::handle_file_keys(self, ui, engine, typing, hovered, [files_at.x, files_at.y]);
        // Ctrl+C / Ctrl+X / Ctrl+V: copy, cut, paste nodes (Windows clipboard)
        self.paste_pending = self.paste_pending.saturating_sub(1);
        if (!typing && hovered) || m_copy || m_cut || self.paste_pending > 0 {
            let (copy, cut, paste) = ui.input(|i| {
                let mut r = (false, false, None);
                for ev in &i.events {
                    match ev {
                        egui::Event::Copy => r.0 = true,
                        egui::Event::Cut => r.1 = true,
                        egui::Event::Paste(t) => r.2 = Some(t.clone()),
                        _ => {}
                    }
                }
                r
            });
            let (copy, cut) = (copy || m_copy, cut || m_cut);
            if paste.is_some() {
                self.paste_pending = 0;
            }
            if copy || cut {
                if let Some(text) = engine.graph.copy_nodes(&targets) {
                    ui.ctx().copy_text(text);
                    self.notice = Some(fill(if cut { t("{} node(s) cut") } else { t("{} node(s) copied") }, &[&targets.len()]));
                    if cut {
                        for id in &targets {
                            engine.graph.remove_healing(*id);
                            if self.viewed == Some(*id) {
                                self.viewed = None;
                            }
                        }
                        self.selection.clear();
                        self.selected = None;
                    }
                }
            }
            if let Some(text) = paste {
                let p = pointer.filter(|p| rect.contains(*p)).unwrap_or(rect.center());
                let at = self.to_graph(origin, p);
                // a single node selected: the pasted nodes connect to it
                let attach = if self.selection.len() <= 1 { self.selected } else { None };
                match engine.graph.paste_nodes(&text, [at.x, at.y], attach) {
                    Some(new) => {
                        if new.iter().any(|&i| matches!(engine.graph.get(i).map(|n| &n.kind), Some(NodeKind::Read { .. }))) {
                            engine.resolve_reads();
                        }
                        self.selection = new.iter().copied().collect();
                        self.selected = new.last().copied();
                        self.notice = Some(fill(t("{} node(s) pasted"), &[&new.len()]));
                    }
                    None => self.notice = Some(t("Ctrl+V: the clipboard holds no Gear Comp nodes").into()),
                }
            }
        }
        // Y tapped (pressed and released without drawing a cut) or Alt+Y: connects the selected
        // nodes to the last clicked one, each on a free input of it; Shift: replaces its main input
        // (active wherever the mouse is: the graph doesn't need to be hovered)
        // (the first press only: the key's auto-repeat after a cut must not arm it again)
        let y_press = ui.input(|i| {
            i.events.iter().any(|e| matches!(e, egui::Event::Key { key: egui::Key::Y, pressed: true, repeat: false, modifiers, .. } if !modifiers.alt && !modifiers.command))
        });
        if y_press && !typing {
            self.y_tap = true;
        }
        if typing || !self.cut_path.is_empty() {
            self.y_tap = false;
        }
        let y_tapped = self.y_tap && ui.input(|i| i.key_released(egui::Key::Y));
        if y_tapped {
            self.y_tap = false;
        }
        if !typing && (y_tapped || ui.input(|i| keys::pressed(i, Act::ConnectSelection))) {
            let replace = ui.input(|i| i.modifiers.shift);
            self.connect_selection(engine, replace);
        }
        // L, U, Shift+X, Ctrl+Up / Down, Alt+B, Alt+Shift+Y (graph_layout_ui.rs)
        self.handle_layout_keys(ui, engine, hovered, typing);
        let (hide_inputs, hide_mask) = ui.input(|i| (keys::pressed(i, Act::HideInputWires), keys::pressed(i, Act::HideMaskWire)));
        if !typing && (hide_inputs || hide_mask) {
            // Alt+H the input wires (masks apart), Alt+Shift+H the mask wire
            let mask = hide_mask;
            for id in &targets {
                if let Some(n) = engine.graph.get_mut(*id) {
                    if mask {
                        n.hide_mask = !n.hide_mask;
                    } else {
                        n.hide_input = !n.hide_input;
                    }
                }
            }
        }
        // "." (numeric keypad or keyboard): a Dot below the selected node, inserted
        // in the stream; without selection, under the mouse
        // (the typed "." counts too: on some keyboards it needs Shift)
        let dot_key = ui.input(|i| keys::pressed(i, Act::InsertDot));
        if !typing && hovered && dot_key {
            match self.selected.and_then(|s| engine.graph.get(s)).map(|n| (n.pos, self.body_h(n))) {
                Some((p, h)) => {
                    let at = self.to_screen(origin, [p[0] + NODE_W * 0.5, p[1] + h + 50.0]);
                    self.create_node(engine, origin, NodeKind::Dot, at, true);
                }
                None => {
                    let at = ui.input(|i| i.pointer.hover_pos()).unwrap_or(rect.center());
                    self.create_node(engine, origin, NodeKind::Dot, at, false);
                }
            }
        }
        if !typing && hovered && ui.input(|i| keys::pressed(i, Act::Thumbnail)) {
            for id in &targets {
                if let Some(n) = engine.graph.get_mut(*id) {
                    if n.kind == NodeKind::Dot {
                        n.stamp = !n.stamp;
                    } else {
                        n.thumb = !n.thumb;
                    }
                }
            }
        }
        // Alt+D: linked copies of the selection (links_ui.rs); elsewhere it opens the Dope Sheet
        if !typing && !self.paint_keys && hovered && ui.input(|i| keys::pressed(i, Act::DuplicateLinked)) {
            crate::links_ui::duplicate_linked(self, engine);
        }
        // groups, LiveGroup, Precomp, clones (groups_ui.rs)
        if !typing && hovered {
            let at = self.to_graph(origin, pointer.filter(|p| rect.contains(*p)).unwrap_or(rect.center()));
            crate::groups_ui::handle_group_keys(self, ui, engine, [at.x, at.y]);
        }
        if !typing && !self.paint_keys && ui.input(|i| keys::pressed(i, Act::Disable)) {
            for id in &targets {
                if let Some(n) = engine.graph.get_mut(*id) {
                    n.disabled = !n.disabled;
                }
            }
        }
        // Viewer inputs: over the graph with a node selected,
        // the key connects the node to the input; elsewhere it switches input.
        let inputs = [
            Act::ViewerInput1,
            Act::ViewerInput2,
            Act::ViewerInput3,
            Act::ViewerInput4,
            Act::ViewerInput5,
            Act::ViewerInput6,
            Act::ViewerInput7,
            Act::ViewerInput8,
            Act::ViewerInput9,
        ];
        for (k, act) in inputs.iter().enumerate() {
            if !typing && !self.paint_keys && ui.input(|i| keys::pressed(i, *act)) {
                if hovered && self.selected.is_some() {
                    if !engine.graph.set_viewer(k, self.selected) {
                        self.notice = Some(fill(t("Input {} locked (right-click to unlock)"), &[&(k + 1)]));
                    }
                }
                engine.graph.viewer_active = k;
                // numpad key pressed twice quickly: go to the input's node in the graph
                if numpad_down(k) {
                    let now = ui.input(|i| i.time);
                    if self.numpad_tap.is_some_and(|(j, t0)| j == k && now - t0 < 0.4) {
                        self.numpad_tap = None;
                        if let Some(id) = engine.graph.viewer[k].filter(|&i| engine.graph.get(i).is_some()) {
                            self.focus_node(id);
                        }
                    } else {
                        self.numpad_tap = Some((k, now));
                    }
                }
            }
        }

        // ↑ / ↓, Ctrl+Alt+A, Alt+I, Q, X (nav.rs)
        self.handle_nav_keys(ui, engine, origin, rect, typing, hovered, pointer);

        // the node list may have changed (deletion, addition, a group opened): re-read it before drawing
        let ids: Vec<usize> = self.view_ids(engine);
        let in_view: std::collections::HashSet<usize> = ids.iter().copied().collect();

        // --- background grid (zoom reference) ---
        // Gear (default background): points of 1.5 px in `line`, every 24 px at 100 %
        let gear = themed;
        let step = 24.0 * z;
        if gear && step > 7.0 {
            let off = Vec2::new(self.pan.x.rem_euclid(step), self.pan.y.rem_euclid(step));
            let mut y = rect.min.y + off.y;
            while y < rect.max.y {
                let mut x = rect.min.x + off.x;
                while x < rect.max.x {
                    painter.circle_filled(Pos2::new(x, y), 0.75, pal.line);
                    x += step;
                }
                y += step;
            }
        }
        let step = 50.0 * z;
        if !gear && step > 8.0 {
            let col = if themed { pal.line } else { Color32::from_gray(36) };
            let off = Vec2::new(self.pan.x.rem_euclid(step), self.pan.y.rem_euclid(step));
            let mut x = rect.min.x + off.x;
            while x < rect.max.x {
                painter.line_segment([Pos2::new(x, rect.min.y), Pos2::new(x, rect.max.y)], Stroke::new(1.0, col));
                x += step;
            }
            let mut y = rect.min.y + off.y;
            while y < rect.max.y {
                painter.line_segment([Pos2::new(rect.min.x, y), Pos2::new(rect.max.x, y)], Stroke::new(1.0, col));
                y += step;
            }
        }

        // --- notes (under the wires and nodes) ---
        self.notes.draw(ui, &painter, engine, &note_scr, z, rect);

        // --- wire drawing: straight lines with an arrow at the end ---
        let wire_w = (st.wire_width * z).clamp(1.0, st.wire_width * 1.6);
        let mut insert: Option<(usize, usize, usize, Vec2)> = None; // (target, input, source, graph position)
        let mut best_d = 8.0f32;
        // Ctrl held over a wire: a yellow point shows where a Dot would go; pulling it (Ctrl + drag)
        // takes a Dot out of the wire, which follows the mouse; a release without a pull adds nothing
        let ctrl_held = ui.input(|i| i.modifiers.command && !i.modifiers.alt);
        let ctrl_press = if resp.drag_started_by(PointerButton::Primary) && ctrl_held { ui.input(|i| i.pointer.press_origin()) } else { None };
        let probe = ctrl_press.or_else(|| if ctrl_held && self.dot_pull.is_none() && hovered && !ui.input(|i| i.pointer.any_down()) { pointer } else { None });
        let mut wire_hit: Option<(usize, usize, usize, Pos2)> = None; // (target, input, source, point on the wire)
        // node moved alone (free, or connected: it then leaves its place, its neighbors
        // rejoin): it can be inserted on a wire
        let free_node = self.dragging_node.or(self.drop_node).filter(|&d| {
            let Some(n) = engine.graph.get(d) else {
                return false;
            };
            !n.inputs.is_empty() && self.selection.len() <= 1
        });
        let free_center = free_node.and_then(|d| engine.graph.get(d)).map(|n| self.rect_for(origin, n).center());
        let mut splice: Option<(usize, usize, usize)> = None; // (target, input, source)
        let mut splice_d = 18.0f32;
        let mut cuts: Vec<(usize, usize)> = Vec::new();
        for &id in &ids {
            let Some(n) = engine.graph.get(id) else {
                continue;
            };
            let r = self.rect_for(origin, n);
            let to_dot = n.kind == NodeKind::Dot;
            for (i, inp) in n.inputs.iter().enumerate() {
                let Some(src) = inp else { continue };
                // a group's hidden links (to its Output, an Input's to the group's input) are not wires
                if i >= n.kind.input_names().len() || !in_view.contains(src) {
                    continue;
                }
                let Some(sn) = engine.graph.get(*src) else {
                    continue;
                };
                let sr = self.rect_for(origin, sn);
                let is_mask = n.kind.input_names().get(i).map(|s| *s == "mask").unwrap_or(false);
                let (from, to) = Self::wire_ends(sr, &sn.kind, r, &n.kind);
                if self.drag_input == Some((id, i)) || [self.drag_head, self.drag_tail].iter().flatten().any(|h| (h.0, h.1) == (id, i)) {
                    continue; // "unhooked" wire: drawn toward the cursor further down
                }
                // Alt+H on this node: wire hidden (except mask), Alt+Shift+H: mask wire hidden;
                // shown again while the node or its source is selected
                if (if is_mask { n.hide_mask } else { n.hide_input }) && !self.selection.contains(&id) && !self.selection.contains(src) {
                    continue;
                }
                if let (Some(c), Some(fnode)) = (free_center, free_node) {
                    if fnode != id && fnode != *src {
                        let dir = to - from;
                        let t = ((c - from).dot(dir) / dir.length_sq().max(1e-6)).clamp(0.0, 1.0);
                        let d = (from + dir * t - c).length();
                        if d < splice_d {
                            splice_d = d;
                            splice = Some((id, i, *src));
                        }
                    }
                }
                // (a wire of the upstream Ctrl+click highlights is lit too)
                let hl = self.selection.contains(&id) || self.selection.contains(src) || (self.nav.hi_set.contains(&id) && self.nav.hi_set.contains(src));
                let crossed = self.cut_path.windows(2).any(|c| segments_cross(c[0], c[1], from, to));
                if crossed {
                    cuts.push((id, i));
                }
                let col = if crossed {
                    Color32::from_rgb(255, 60, 60)
                } else if gear && is_mask {
                    pal.signal
                } else if gear && hl {
                    pal.ink
                } else if gear {
                    pal.line_control
                } else if hl {
                    rgb(st.wire_selected)
                } else {
                    rgb(st.wire_color)
                };
                // Gear: 1.5 px straight wires; a mask's in `signal` dashes
                let w = if gear { (1.5 * z).clamp(1.0, 2.0) } else { wire_w };
                if gear && is_mask {
                    painter.add(egui::Shape::dashed_line(&[from, to], Stroke::new(w, col), (5.0 * z).max(3.0), (4.0 * z).max(2.5)));
                } else {
                    painter.line_segment([from, to], Stroke::new(w, col));
                }
                // arrow
                let dir = to - from;
                let len = dir.length();
                if len > 12.0 * z {
                    let u = dir / len;
                    let nrm = Vec2::new(-u.y, u.x);
                    // follows the zoom, never smaller than 80 % of the setting
                    let s = if gear { (6.0 * z).max(5.0) } else { (st.arrow_size * z).max(st.arrow_size * 0.8) };
                    // on a Dot, the tip touches its edge (the wire arrives at its center); on a
                    // connected mask input (without point), it touches the node; otherwise the input point
                    let tip = if to_dot {
                        to - u * (r.width() * 0.5 * DOT_DRAWN + 1.0)
                    } else {
                        to
                    };
                    // the tip can be grabbed to connect the wire elsewhere
                    // the arrow can only be grabbed on its body: the input point keeps priority
                    let near_pin = pointer.is_some_and(|p| p.distance(to) < handle * 1.8);
                    let mut col = col;
                    if !near_pin {
                        let grab = ui.interact(Rect::from_center_size(tip - u * s * 0.7, Vec2::splat(s * 1.4)), ui.id().with(("arrow", id, i)), Sense::drag());
                        if grab.drag_started_by(PointerButton::Primary) {
                            if ui.input(|i| i.modifiers.shift) {
                                // Shift+drag: a copy of the wire, from the same node, to drop on
                                // another input (this one stays connected)
                                self.drag_from = Some(*src);
                            } else {
                                self.drag_head = Some((id, i, *src));
                            }
                        }
                        if grab.hovered() {
                            col = Color32::WHITE;
                        }
                    }
                    painter.add(egui::Shape::convex_polygon(vec![tip, tip - u * s + nrm * s * 0.55, tip - u * s - nrm * s * 0.55], col, if gear { Stroke::NONE } else { Stroke::new(1.0, Color32::from_black_alpha(140)) }));
                    // the wire's start can be grabbed too, just past the output point (which keeps
                    // priority: pulling from it starts a new wire)
                    if len > 2.0 * (handle * 2.0 + s * 1.4) && !pointer.is_some_and(|p| p.distance(from) < handle * 1.8) {
                        let at = from + u * (handle * 2.0 + s * 0.7);
                        let grab = ui.interact(Rect::from_center_size(at, Vec2::splat(s * 1.4)), ui.id().with(("tail", id, i)), Sense::drag());
                        if grab.drag_started_by(PointerButton::Primary) {
                            self.drag_tail = Some((id, i, *src));
                        }
                        if grab.hovered() {
                            painter.circle_filled(at, (s * 0.3).max(2.5), Color32::WHITE);
                        }
                    }
                    // the input it arrives at, beside the wire near the arrow: "mask", and A / B
                    // (or the other names) on a node with several named inputs, so a Merge tells
                    // which wire is which
                    let names = n.kind.input_names();
                    let named = names.iter().filter(|s| !s.is_empty()).count();
                    let label = names.get(i).copied().filter(|s| !s.is_empty() && (is_mask || named >= 2));
                    if let (Some(label), false, true) = (label, to_dot, z >= 0.35) {
                        let side = if nrm.y <= 0.0 { nrm } else { -nrm };
                        let at = tip - u * (s + len.min(160.0 * z) * 0.25) + side * 9.0 * z;
                        let fs = (10.0 * st.text_size / 13.0 * z).max(6.0);
                        let ink = match (gear, hl) {
                            (true, true) => pal.ink,
                            (true, false) => pal.ink_muted,
                            (false, true) => rgb(st.wire_selected),
                            (false, false) => soft(180),
                        };
                        painter.text(at, Align2::CENTER_CENTER, label, FontId::new(fs, crate::theme::node_family()), ink);
                    }
                }
                // the wire nearest the Ctrl pointer, for the Dot
                if let Some(p) = probe {
                    let t = ((p - from).dot(dir) / dir.length_sq().max(1e-6)).clamp(0.0, 1.0);
                    let q = from + dir * t;
                    let d = (q - p).length();
                    if d < best_d {
                        best_d = d;
                        wire_hit = Some((id, i, *src, q));
                    }
                }
            }
        }
        if let Some((to, slot, src, q)) = wire_hit {
            if ctrl_press.is_some() {
                insert = Some((to, slot, src, self.to_graph(origin, q)));
            } else {
                // the point to pull: a small yellow diamond on the wire
                let s = (5.0 * z).clamp(3.5, 7.0);
                let pts = vec![q + Vec2::new(0.0, -s), q + Vec2::new(s, 0.0), q + Vec2::new(0.0, s), q + Vec2::new(-s, 0.0)];
                painter.add(egui::Shape::convex_polygon(pts, Color32::from_rgb(255, 215, 0), Stroke::new(1.0, Color32::from_black_alpha(160))));
            }
        }
        // cutter path, then cut on release
        if self.cut_path.len() >= 2 {
            painter.add(egui::Shape::line(self.cut_path.clone(), Stroke::new(1.5, Color32::from_rgb(255, 60, 60))));
        }
        if cut_done {
            for (id, i) in &cuts {
                if let Some(n) = engine.graph.get_mut(*id) {
                    n.inputs[*i] = None;
                }
            }
            if !cuts.is_empty() {
                self.notice = Some(fill(t("{} wire(s) cut"), &[&cuts.len()]));
            }
            self.cut_path.clear();
        }
        // wire targeted by a node being moved: highlighted; on release, the node is inserted on it
        if let (Some((to, slot, src)), Some(fnode)) = (splice, free_node) {
            if self.dragging_node.is_some() {
                // the node's input that takes the wire: its main one, right clicks choose another
                let k = self.cycle_splice_input(engine, fnode, rmb);
                if let (Some(sn), Some(tn)) = (engine.graph.get(src), engine.graph.get(to)) {
                    let (a, b) = Self::wire_ends(self.rect_for(origin, sn), &sn.kind, self.rect_for(origin, tn), &tn.kind);
                    painter.line_segment([a, b], Stroke::new(wire_w * 2.5, Color32::from_rgb(90, 190, 255)));
                    self.draw_splice_input(&painter, engine, fnode, k, a + (b - a) * 0.5);
                }
            } else if self.drop_node == Some(fnode) {
                // refused (a loop): nothing has moved, and the reason is said
                if !move_onto_wire_at(&mut engine.graph, fnode, self.splice_choice(fnode), src, (to, slot)) {
                    self.notice = Some(t("That would make a loop: the node stays where it was").into());
                }
            }
        }
        self.drop_node = None;
        self.end_cycles(self.drag_from.is_some() || self.drag_head.is_some(), self.dragging_node.is_some());
        if let (Some((to, slot)), Some(p)) = (self.drag_input, pointer) {
            if let Some(tn) = engine.graph.get(to) {
                let tr = self.rect_for(origin, tn);
                let b = if tn.kind == NodeKind::Dot { tr.center() } else { Self::input_pos(&tn.kind, tr, slot, tn.inputs.len(), z) };
                painter.line_segment([p, b], Stroke::new(2.0, Color32::YELLOW));
                wire_arrow(&painter, p, b, z, Color32::YELLOW);
            }
        }
        if let Some((to, slot, src, gp)) = insert {
            let count = engine.graph.ids().count();
            let dot = engine.graph.add(&format!("Dot{}", count + 1), NodeKind::Dot, vec![Some(src)], [gp.x, gp.y]);
            if let Some(n) = engine.graph.get_mut(to) {
                n.inputs[slot] = Some(dot);
            }
            self.selected = Some(dot);
            self.selection.clear();
            self.selection.insert(dot);
            // pulled out of the wire: it follows the mouse, no selection rectangle meanwhile
            self.dot_pull = Some(dot);
            self.marquee = None;
        }
        if let Some(d) = self.dot_pull {
            match pointer.filter(|_| ui.input(|i| i.pointer.primary_down())) {
                Some(p) => {
                    let g = self.to_graph(origin, p);
                    if let Some(n) = engine.graph.get_mut(d) {
                        n.pos = [g.x, g.y];
                    }
                }
                None => self.dot_pull = None,
            }
        }
        if let (Some(from), Some(p)) = (self.drag_from, pointer) {
            if let Some(sn) = engine.graph.get(from) {
                let sr = self.rect_for(origin, sn);
                let a = if sn.kind == NodeKind::Dot { sr.center() } else { Self::output_of(&sn.kind, sr) };
                painter.line_segment([a, p], Stroke::new(2.0, Color32::YELLOW));
                wire_arrow(&painter, a, p, z, Color32::YELLOW);
            }
        }
        if let (Some((to, slot, _)), Some(p)) = (self.drag_tail, pointer) {
            if let Some(tn) = engine.graph.get(to) {
                let tr = self.rect_for(origin, tn);
                let b = if tn.kind == NodeKind::Dot { tr.center() } else { Self::input_pos(&tn.kind, tr, slot, tn.inputs.len(), z) };
                painter.line_segment([p, b], Stroke::new(2.0, Color32::YELLOW));
                wire_arrow(&painter, p, b, z, Color32::YELLOW);
            }
        }
        if let (Some((_, _, src)), Some(p)) = (self.drag_head, pointer) {
            if let Some(sn) = engine.graph.get(src) {
                let sr = self.rect_for(origin, sn);
                let a = if sn.kind == NodeKind::Dot { sr.center() } else { Self::output_of(&sn.kind, sr) };
                painter.line_segment([a, p], Stroke::new(2.0, Color32::YELLOW));
                wire_arrow(&painter, a, p, z, Color32::YELLOW);
            }
        }

        // --- node drawing ---
        // the nodes that feed the active viewer (their status point is light, Gear)
        let feeding: std::collections::HashSet<usize> = {
            let mut seen = std::collections::HashSet::new();
            let mut stack: Vec<usize> = engine.graph.viewed().into_iter().collect();
            while let Some(k) = stack.pop() {
                if seen.insert(k) {
                    if let Some(n) = engine.graph.get(k) {
                        stack.extend(n.inputs.iter().flatten().copied());
                    }
                }
            }
            seen
        };
        let dragging_wire = self.drag_from.is_some() || self.drag_head.is_some() || self.drag_tail.is_some() || self.drag_input.is_some();
        let mut new_hits: Vec<(usize, Rect, bool)> = Vec::new();
        let show_text = z >= 0.35;
        let text_k = st.text_size / 13.0;
        let font = |size: f32| FontId::new((size * text_k * z).max(6.0), crate::theme::node_family());
        let text_col = rgb(st.text_color);
        for &id in &ids {
            let Some(n) = engine.graph.get(id) else {
                continue;
            };
            let r = self.rect_for(origin, n);
            if !r.intersects(rect) {
                continue;
            }
            if n.kind == NodeKind::Dot {
                let rad = r.width() * 0.5 * DOT_DRAWN;
                // no input: small wire above, to drag to an output
                if n.inputs.first().copied().flatten().is_none() && self.drag_input != Some((id, 0)) {
                    let top = Pos2::new(r.center().x, r.min.y - dot_stub(z));
                    let hot = pointer.is_some_and(|p| Rect::from_two_pos(top - Vec2::new(handle * 1.5, handle), Pos2::new(r.center().x + handle * 1.5, r.min.y)).contains(p));
                    let col = if hot { Color32::WHITE } else { rgb(st.wire_color) };
                    let edge = r.center() - Vec2::new(0.0, rad);
                    painter.line_segment([top, edge], Stroke::new(wire_w, col));
                    wire_arrow(&painter, top, edge, z, col);
                }
                painter.circle_filled(r.center(), rad, Color32::from_gray(150));
                let ring = if self.selection.contains(&id) {
                    Stroke::new(2.0, Color32::from_rgb(255, 200, 60))
                } else {
                    Stroke::new(1.0, Color32::from_gray(60))
                };
                painter.circle_stroke(r.center(), rad, ring);
                // thumbnail of the passing image, under the point, and its title
                if self.thumbs_on && n.stamp {
                    if let Some(t) = thumbs.get(id, ThumbKind::Image) {
                        let w = NODE_W * 0.9 * z;
                        let h = w / t.aspect.max(0.1);
                        let tr = Rect::from_min_size(Pos2::new(r.center().x - w * 0.5, r.max.y + 6.0 * z), Vec2::new(w, h));
                        new_hits.push((id, tr, false));
                        painter.rect_filled(tr, 0, Color32::BLACK);
                        painter.image(t.tex.id(), tr, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                        painter.rect_stroke(tr, 0, Stroke::new(1.0, Color32::from_gray(90)), StrokeKind::Outside);
                        if show_text {
                            painter.text(Pos2::new(tr.center().x, tr.max.y + 4.0 * z), Align2::CENTER_TOP, dot_title(engine, id), font(12.0), text_col);
                        }
                    }
                }
                continue;
            }
            let mut fill = n.color.map(|c| Color32::from_rgb(c[0], c[1], c[2])).unwrap_or_else(|| kind_color(&n.kind));
            if n.disabled {
                fill = fill.gamma_multiply(if gear { 0.4 } else { 0.5 });
            }
            let round = if gear { 10.0 * z } else if st.node_round <= 0.0 { 0.0 } else { (st.node_round * z).max(1.0) };
            let shape = kind_geo(&n.kind);
            if shape.is_none() {
                painter.rect_filled(r, round, fill);
            }
            // a light node (Bokeh's yellow…): its name in dark, the light text was unreadable
            let lum = |c: Color32| 0.2126 * c.r() as f32 + 0.7152 * c.g() as f32 + 0.0722 * c.b() as f32;
            let text_col = if gear && lum(fill) > 150.0 {
                Color32::from_rgb(0x15, 0x17, 0x1b)
            } else if lum(fill) > 150.0 && lum(text_col) > 128.0 {
                Color32::from_gray(25)
            } else {
                text_col
            };
            let text_col = if gear && n.disabled { text_col.gamma_multiply(0.4) } else { text_col };
            let border = if self.selection.contains(&id) {
                // Gear: the selected node outlined in the theme's `signal` (2 px), unless the user
                // chose a colour of their own in the graph settings
                let sel = if st.selected_color == crate::prefs::GraphStyle::default().selected_color { crate::gear_theme::look().pal.signal } else { rgb(st.selected_color) };
                Stroke::new(st.border_width.max(1.0) * 2.0, sel)
            } else {
                Stroke::new(st.border_width, rgb(st.border_color))
            };
            if let Some(geo) = shape {
                let selected = self.selection.contains(&id);
                let look = ShapeLook {
                    fill,
                    line: text_col.gamma_multiply(0.75),
                    ink: bright,
                    status: gear.then(|| if feeding.contains(&id) { pal.ink } else { pal.line_control }),
                    border: (!gear).then_some(border),
                    ring: (gear && selected).then_some(border.color),
                };
                self.draw_shape(&painter, geo, n, r, look);
            } else if gear {
                // Gear: no outline; selected, a `signal` ring 3 px off the node
                if self.selection.contains(&id) {
                    painter.rect_stroke(r.expand(3.0 * z.max(0.5)), round + 3.0 * z, Stroke::new(2.0, border.color), StrokeKind::Middle);
                }
            } else {
                painter.rect_stroke(r, round, border, StrokeKind::Outside);
            }
            // the label under the name, smaller and weaker, in the line the body grew by
            let label_h = if Self::has_label(n) { LABEL_H * z } else { 0.0 };
            // and above it, a Read's or a Write's file name (Q)
            let file_h = if nav::shows_file(n) { LABEL_H * z } else { 0.0 };
            let foot_h = label_h + file_h;
            if show_text && file_h > 0.0 {
                nav::draw_file_line(&painter, n, r, label_h, z, font(10.0), text_col.gamma_multiply(0.8));
            }
            if gear && shape.is_none() && !self.shows_thumb(n) {
                // Gear: the status point, then the name (13 bold), on the left at 28 px; nothing
                // else (the label the user wrote goes in its own line under the body)
                let on = feeding.contains(&id);
                let dot_col = if on { Color32::from_rgb(0xec, 0xe6, 0xdc) } else { Color32::from_black_alpha(110) };
                let mid_y = r.min.y + (r.height() - foot_h) * 0.5;
                painter.circle_filled(Pos2::new(r.min.x + 14.0 * z, mid_y), 3.0 * z.max(0.5), dot_col);
                if show_text {
                    let left = r.min.x + 28.0 * z;
                    let room = r.max.x - 10.0 * z - left;
                    let name_f = FontId::new((13.0 * text_k * z).max(6.0), crate::theme::bold_family());
                    let name = fit_text(&painter, &n.name, &name_f, room);
                    let g = painter.layout_no_wrap(name, name_f, text_col);
                    let gw = g.size().x;
                    painter.galley(Pos2::new(left, mid_y - g.size().y * 0.5), g, text_col);
                    if n.disabled {
                        painter.line_segment([Pos2::new(left, mid_y), Pos2::new(left + gw, mid_y)], Stroke::new(1.0, text_col));
                    }
                }
            }
            if show_text && label_h > 0.0 {
                let f = font(10.0);
                let text = fit_text(&painter, n.label.trim(), &f, r.width() - 8.0 * z);
                painter.text(
                    Pos2::new(r.center().x, r.max.y - label_h * 0.5 - 2.0 * z),
                    Align2::CENTER_CENTER,
                    text,
                    f,
                    text_col.gamma_multiply(0.7),
                );
            }
            if self.shows_thumb(n) {
                if show_text {
                    painter.text(Pos2::new(r.center().x, r.min.y + 12.0 * z), Align2::CENTER_CENTER, &n.name, font(13.0), text_col);
                }
                let area = Rect::from_min_max(r.min + Vec2::new(5.0, 23.0) * z, r.max - Vec2::new(5.0 * z, 7.0 * z + foot_h));
                let img = thumbs.get(id, ThumbKind::Image);
                let mask = thumbs.get(id, ThumbKind::Mask);
                let slots: Vec<(&crate::thumbs::Thumb, bool)> = match (img, mask) {
                    (Some(i), Some(m)) => vec![(i, false), (m, true)],
                    (Some(i), None) => vec![(i, false)],
                    (None, Some(m)) => vec![(m, true)],
                    (None, None) => vec![],
                };
                let n_slots = slots.len().max(1) as f32;
                let gap = 4.0 * z;
                let cell_w = (area.width() - gap * (n_slots - 1.0)) / n_slots;
                for (k, (t, is_mask)) in slots.iter().enumerate() {
                    let cell = Rect::from_min_size(Pos2::new(area.min.x + k as f32 * (cell_w + gap), area.min.y), Vec2::new(cell_w, area.height()));
                    let (w, h) = if t.aspect > cell.width() / cell.height() {
                        (cell.width(), cell.width() / t.aspect)
                    } else {
                        (cell.height() * t.aspect, cell.height())
                    };
                    let tr = Rect::from_center_size(cell.center(), Vec2::new(w, h));
                    new_hits.push((id, tr, *is_mask));
                    painter.rect_filled(tr, 0, Color32::BLACK);
                    painter.image(t.tex.id(), tr, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                    let stroke = if *is_mask { Stroke::new(1.0, Color32::from_gray(220)) } else { Stroke::new(1.0, Color32::from_gray(60)) };
                    painter.rect_stroke(tr, 0, stroke, StrokeKind::Outside);
                }
            } else if show_text && !gear && shape.is_none() {
                // an Add-on Task node: its task's name under the node's name; the label's
                // line (if any) is left out of the body
                let sub = match &n.kind {
                    NodeKind::Workflow(wp) => crate::workflow_ui::display_name(wp),
                    _ => None,
                };
                let mid = Pos2::new(r.center().x, r.min.y + (r.height() - foot_h) * 0.5);
                match sub {
                    Some(s) => {
                        painter.text(mid - Vec2::new(0.0, 5.0 * z), Align2::CENTER_CENTER, &n.name, font(13.0), text_col);
                        painter.text(mid + Vec2::new(0.0, 7.0 * z), Align2::CENTER_CENTER, s, font(10.0), text_col.gamma_multiply(0.75));
                    }
                    None => {
                        painter.text(mid, Align2::CENTER_CENTER, &n.name, font(13.0), text_col);
                    }
                }
            }
            if n.disabled {
                // crossed out (a red diagonal across the whole node), on top of its darker fill:
                // seen at a glance, even zoomed out
                let red = if gear { crate::theme::error() } else { Color32::from_rgb(230, 70, 70) };
                if gear {
                    painter.line_segment([r.left_bottom() + Vec2::new(4.0, -4.0) * z, r.right_top() + Vec2::new(-4.0, 4.0) * z], Stroke::new(2.0 * z.max(0.6), red));
                } else {
                    painter.line_segment([r.left_center(), r.right_center()], Stroke::new(2.0, red));
                }
            }
            // badge at the top-left corner: red for an error (a missing file or frame, code that
            // does not compile…), amber for a warning, "?" for a node type of a newer Gear Comp; every
            // message under the node while the mouse is over it
            let issues = engine.node_issues(id);
            let badge = match &n.kind {
                NodeKind::Unknown { .. } => Some((UNKNOWN_COLOR, "?")),
                _ if issues.iter().any(|i| i.severity == adam_engine::Severity::Error) => Some((MISSING_COLOR, "!")),
                _ if !issues.is_empty() => Some((WARNING_COLOR, "!")),
                _ => None,
            };
            if let Some((col, mark)) = badge {
                let c = r.min + Vec2::splat(1.0 * z);
                let rad = (8.0 * z).max(4.0);
                painter.circle_filled(c, rad, col);
                painter.circle_stroke(c, rad, Stroke::new(1.0, Color32::BLACK));
                if show_text {
                    painter.text(c, Align2::CENTER_CENTER, mark, font(11.0), Color32::WHITE);
                }
                if pointer.is_some_and(|p| p.distance(c) <= rad * 1.5 || r.contains(p)) {
                    let msg = issues.iter().map(|i| crate::i18n::t_dyn(&i.text)).collect::<Vec<_>>().join("\n");
                    let at = Pos2::new(r.min.x, r.max.y + 6.0 * z);
                    let g = painter.layout_no_wrap(msg, FontId::proportional(12.0), Color32::WHITE);
                    let bg = Rect::from_min_size(at, g.size()).expand(3.0);
                    painter.rect_filled(bg, 2, Color32::from_black_alpha(220));
                    painter.rect_stroke(bg, 2, Stroke::new(1.0, col), StrokeKind::Outside);
                    painter.galley(at, g, Color32::WHITE);
                }
            }
            // node buffer (Ctrl+B): a small tag astride the top left corner
            if engine.graph.is_buffered(id) {
                crate::panels::buffer_badge(&painter, r, z, show_text);
            }
            // Gear: a round accent badge astride the top right corner, the viewer's number
            if gear {
                let mut bx = r.max.x - 2.0 * z;
                for k in (0..adam_engine::VIEWER_INPUTS).rev() {
                    if engine.graph.viewer[k] != Some(id) {
                        continue;
                    }
                    let c = Pos2::new(bx, r.min.y + 2.0 * z);
                    let rad = 8.0 * z.max(0.6);
                    let active = engine.graph.viewer_active == k;
                    painter.circle_filled(c, rad, if active { pal.accent } else { pal.accent.gamma_multiply(0.55) });
                    if show_text {
                        painter.text(c, Align2::CENTER_CENTER, format!("{}", k + 1), FontId::new((10.0 * z).max(6.0), crate::theme::bold_family()), pal.on_accent);
                    }
                    bx -= 18.0 * z;
                }
            }
            // bookmarked (Ctrl+Shift+B): a ribbon on the top-left corner
            if n.bookmark {
                crate::bookmarks::paint_ribbon(&painter, r, z);
            }
            // nodes that run a learned model: a "MODEL" tag at the bottom-right corner, what model
            // and where it runs while the mouse is over the tag; nodes of OpenFX plug-ins: an
            // "OFX" tag, the plug-in's id and version
            if let Some((label, tag_color)) = node_tag(&n.kind) {
                let f = font(10.0);
                let g = painter.layout_no_wrap(label.to_string(), f.clone(), Color32::WHITE);
                let tag = Rect::from_min_size(Pos2::new(r.max.x - g.size().x - 7.0 * z, r.max.y - g.size().y - 3.0 * z), g.size() + Vec2::new(5.0 * z, 1.0 * z));
                if z >= 0.45 {
                    painter.rect_filled(tag, 3.0 * z, tag_color);
                    painter.rect_stroke(tag, 3.0 * z, Stroke::new(1.0, Color32::from_black_alpha(160)), StrokeKind::Outside);
                    if show_text {
                        painter.text(tag.center(), Align2::CENTER_CENTER, label, f, Color32::WHITE);
                    }
                }
                if let Some(what) = pointer.is_some_and(|p| tag.expand(3.0).contains(p)).then(|| node_tag_text(&n.kind)).flatten() {
                    let at = Pos2::new(r.min.x, r.max.y + 6.0 * z);
                    let g = painter.layout(what, FontId::proportional(12.0), Color32::WHITE, 360.0);
                    let bg = Rect::from_min_size(at, g.size()).expand(3.0);
                    painter.rect_filled(bg, 2, Color32::from_black_alpha(220));
                    painter.rect_stroke(bg, 2, Stroke::new(1.0, tag_color), StrokeKind::Outside);
                    painter.galley(at, g, Color32::WHITE);
                }
            }
            // swatches of the viewer inputs connected to this node (green = active)
            let mut slot_x = r.max.x - 10.0 * z;
            for k in (0..adam_engine::VIEWER_INPUTS).rev() {
                if gear {
                    break;
                }
                if engine.graph.viewer[k] != Some(id) {
                    continue;
                }
                let active = engine.graph.viewer_active == k;
                let b = Rect::from_center_size(Pos2::new(slot_x, r.min.y + 12.0 * z), Vec2::splat(12.0 * z));
                let col = if active { Color32::from_rgb(60, 200, 90) } else { Color32::from_rgb(70, 110, 80) };
                painter.rect_filled(b, 2, col);
                if show_text {
                    painter.text(b.center(), Align2::CENTER_CENTER, format!("{}", k + 1), font(10.0), Color32::BLACK);
                }
                slot_x -= 14.0 * z;
            }
            let n_in = n.kind.input_names().len();
            let names = n.kind.input_names();
            if gear {
                // Gear: points of 7 px (`surface` ringed in `line_control`), only while the node is
                // under the mouse or a wire is being pulled; the inputs' names beside them then
                let near = pointer.is_some_and(|p| r.expand(18.0 * z.max(0.5)).contains(p));
                if near || dragging_wire {
                    // 7 px at the default size (0.8), scaled by Settings > Graph > connection points
                    let pr = 3.5 * z.max(0.7) * st.pin_scale / crate::prefs::GraphStyle::default().pin_scale;
                    for i in 0..n_in {
                        if self.drag_input == Some((id, i)) {
                            continue;
                        }
                        let ip = Self::input_pos(&n.kind, r, i, n_in, z);
                        let hl = hovered_input == Some((id, i)) && dragging_wire;
                        painter.circle_filled(ip, pr, if hl { pal.accent } else { pal.surface });
                        painter.circle_stroke(ip, pr, Stroke::new(1.0, pal.line_control));
                        if show_text && near && !names.get(i).is_none_or(|s| s.is_empty()) && n.inputs[i].is_none() {
                            let (off, align) = if (ip.x - r.min.x).abs() < 0.5 {
                                (Vec2::new(-8.0, 0.0), Align2::RIGHT_CENTER)
                            } else if (ip.x - r.max.x).abs() < 0.5 {
                                (Vec2::new(8.0, 0.0), Align2::LEFT_CENTER)
                            } else {
                                (Vec2::new(0.0, -10.0), Align2::CENTER_CENTER)
                            };
                            painter.text(ip + off * z, align, names[i], font(10.0), pal.ink_muted);
                        }
                    }
                    let op = Self::output_of(&n.kind, r);
                    painter.circle_filled(op, pr, pal.surface);
                    painter.circle_stroke(op, pr, Stroke::new(1.0, pal.line_control));
                }
                continue;
            }
            for i in 0..n_in {
                let ip = Self::input_pos(&n.kind, r, i, n_in, z);
                let hl = hovered_input == Some((id, i)) && (self.drag_from.is_some() || self.drag_head.is_some() || self.drag_tail.is_some());
                let is_mask = names.get(i) == Some(&"mask");
                let plugged = n.inputs[i].is_some();
                let col = if hl { Color32::YELLOW } else { soft(200) };
                // mask input: a point (none once connected: the wire arrives alone); the others:
                // a short arrow while free, nothing once connected (the wire carries the arrow)
                if is_mask {
                    if !plugged || hl {
                        painter.circle_filled(ip, handle, col);
                    }
                } else if !plugged {
                    // being dragged: the arrow follows the mouse (drawn further up), not here
                    if self.drag_input == Some((id, i)) {
                        continue;
                    }
                    let a = Self::input_stub(&n.kind, r, i, n_in, z);
                    let d = ip - a;
                    let u = d / d.length().max(1e-3);
                    let near = pointer.is_some_and(|p| seg_dist(p, a, ip) < GRAB.max(handle * 1.5));
                    let col = if hl {
                        Color32::YELLOW
                    } else if near {
                        bright
                    } else {
                        soft(205)
                    };
                    let s = (12.0 * z).clamp(6.0, 18.0);
                    let w = (st.wire_width * 1.6 * z).clamp(1.5, st.wire_width * 2.4);
                    painter.line_segment([a, ip - u * s * 0.8], Stroke::new(w, col));
                    let nrm = Vec2::new(-u.y, u.x);
                    painter.add(egui::Shape::convex_polygon(vec![ip, ip - u * s + nrm * s * 0.45, ip - u * s - nrm * s * 0.45], col, Stroke::NONE));
                    if show_text && !names[i].is_empty() {
                        // beside the arrow, toward its middle, on the outer side
                        let side = if u.x > 0.05 { -1.0 } else if u.x < -0.05 { 1.0 } else { -1.0 };
                        let at = a + d * 0.45 + Vec2::new(side * 9.0 * z, 0.0);
                        let align = if side < 0.0 { Align2::RIGHT_CENTER } else { Align2::LEFT_CENTER };
                        painter.text(at, align, names[i], font(13.0), col);
                    }
                    continue;
                } else if hl {
                    painter.circle_filled(ip, handle, col);
                }
                let mask_plugged = is_mask && plugged;
                // connected (not a mask): the label beside the wire, a little before its arrow
                let ends = n.inputs[i].and_then(|s| engine.graph.get(s)).map(|sn| Self::wire_ends(self.rect_for(origin, sn), &sn.kind, r, &n.kind));
                if let (true, false, Some((sp, tp))) = (show_text && !names[i].is_empty(), is_mask, ends) {
                    let d = tp - sp;
                    if d.length() > 30.0 * z {
                        let u = d / d.length();
                        let side = if u.x > 0.05 { -1.0 } else { 1.0 };
                        let at = tp - u * 26.0 * z + Vec2::new(side * 9.0 * z, 0.0);
                        let align = if side < 0.0 { Align2::RIGHT_CENTER } else { Align2::LEFT_CENTER };
                        painter.text(at, align, names[i], font(13.0), soft(205));
                    }
                    continue;
                }
                if show_text && !names[i].is_empty() && !mask_plugged {
                    // label outside the node, on the input side
                    let (off, align) = if (ip.x - r.min.x).abs() < 0.5 {
                        (Vec2::new(-8.0, -9.0), Align2::RIGHT_CENTER)
                    } else if (ip.x - r.max.x).abs() < 0.5 {
                        (Vec2::new(8.0, -9.0), Align2::LEFT_CENTER)
                    } else {
                        (Vec2::new(0.0, -10.0), Align2::CENTER_CENTER)
                    };
                    if show_text {
                        painter.text(ip + off * z, align, names[i], font(10.0), soft(180));
                    }
                }
            }
            painter.circle_filled(Self::output_of(&n.kind, r), handle, soft(200));
        }

        self.viewed = engine.graph.viewed();
        crate::links_ui::draw_marks(self, &painter, engine, origin, z);
        // Ctrl+click: the highlighted upstream (nav.rs)
        self.draw_upstream(&painter, engine, origin);
        crate::files_ui::draw_expr_links(self, &painter, engine, origin, z);

        // --- assistant guide: orange frames around the step's nodes, bubble with its text ---
        if let Some(g) = &engine.guide {
            if let Some(s) = g.current() {
                let pulse = 0.55 + 0.45 * (ui.input(|i| i.time) * 3.0).sin().abs() as f32;
                let orange = Color32::from_rgb(255, 150, 30);
                let mut around = Rect::NOTHING;
                for &id in &s.nodes {
                    if let Some(n) = engine.graph.get(id) {
                        let r = self.rect_for(origin, n).expand(5.0);
                        painter.rect_stroke(r, 5.0, Stroke::new(3.0, orange.gamma_multiply(pulse)), StrokeKind::Outside);
                        crate::guide_ui::spot(ui.ctx(), ui.layer_id(), r.intersect(rect));
                        around = around.union(r);
                    }
                }
                // a step showing an interface element has its text beside that element
                if !s.text.is_empty() && (s.ui.is_empty() || !s.nodes.is_empty()) {
                    let head = if g.steps.len() > 1 { format!("{} / {} · ", g.step + 1, g.steps.len()) } else { String::new() };
                    let ink = Color32::from_gray(25);
                    let galley = painter.layout(format!("{head}{}", s.text), FontId::proportional(13.0), ink, 280.0);
                    let at = if around.is_positive() { Pos2::new(around.right() + 16.0, around.top()) } else { rect.left_top() + Vec2::new(20.0, 20.0) };
                    let b = Rect::from_min_size(at, galley.size() + Vec2::splat(16.0));
                    if around.is_positive() {
                        painter.line_segment([Pos2::new(around.right() + 3.0, around.top() + 12.0), Pos2::new(b.left(), b.top() + 12.0)], Stroke::new(2.0, orange));
                    }
                    painter.rect_filled(b, 6.0, Color32::from_rgb(255, 218, 150));
                    painter.rect_stroke(b, 6.0, Stroke::new(2.0, orange), StrokeKind::Inside);
                    painter.galley(b.min + Vec2::splat(8.0), galley, ink);
                    crate::guide_ui::spot(ui.ctx(), ui.layer_id(), b.intersect(rect));
                }
            }
        }

        // --- zoom indicator and the mouse's reminders ---
        // wrapped before the overview's corner (bottom right) instead of running under it, on a veil
        // of the graph's own ground: the nodes and wires that pass there no longer read through the
        // text; in the theme's muted ink (4.5:1) on the default ground
        {
            let hint = fill(
                t("{} % · scroll: zoom · middle-drag / Alt: pan · middle-click: fit all · double-click: add node · Y + drag: cut wires · F: frame · left-drag: select · shake: detach · 1-4: viewer · Ctrl+click wire: Dot · T: thumbnail · Alt+H: hide inputs · ↑ / ↓: walk the tree · Ctrl+click: upstream · Alt+I: info · Q: file names · X: command"),
                &[&format!("{:.0}", self.zoom * 100.0)],
            );
            let ground = if themed { pal.sunken } else { rgb(st.background) };
            let wrap = (rect.width() - 16.0 - if self.style.overview { 256.0 } else { 0.0 }).max(200.0);
            let galley = painter.layout(hint, FontId::new(11.0, crate::theme::node_family()), soft(140), wrap);
            let at = rect.left_bottom() + Vec2::new(8.0, -8.0 - galley.size().y);
            painter.rect_filled(Rect::from_min_size(at, galley.size()).expand2(Vec2::new(6.0, 4.0)), 4.0, ground.gamma_multiply(0.88));
            painter.galley(at, galley, soft(140));
        }

        self.thumb_hits = new_hits;
        // --- drag-and-drop of files from Explorer: one Read per EXR ---
        let (dropped, hovering_files) =
            ui.ctx().input(|i| (i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect::<Vec<_>>(), !i.raw.hovered_files.is_empty()));
        let from_menu = !import.is_empty();
        let dropped = if from_menu { import } else { dropped };
        if hovering_files {
            painter.rect_filled(rect.shrink(6.0), 8, Color32::from_rgba_unmultiplied(90, 160, 255, 30));
            painter.rect_stroke(rect.shrink(6.0), 8, Stroke::new(2.0, Color32::from_rgb(90, 160, 255)), StrokeKind::Inside);
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                t("Drop images to create Read nodes, a scene (.gcomp) to open it, or a ComfyUI workflow (.json) to make a node that runs it"),
                FontId::new(18.0, crate::theme::node_family()),
                Color32::from_rgb(170, 210, 255),
            );
        }
        self.follow_imports(engine, ui.ctx());
        if !dropped.is_empty() {
            // where the files were let go: during a drag from Explorer the window gets no mouse
            // move, so the cursor is asked to the system
            let drop_at = if from_menu { None } else { os_cursor_pos(ui.ctx()).or(pointer).filter(|p| rect.contains(*p)) };
            let base = drop_at.unwrap_or(rect.center());
            // dropped on a Read: its file is replaced (the downstream graph follows, by layer names)
            let target_read = drop_at.and_then(|p| {
                ids.iter().copied().find(|&i| {
                    engine.graph.get(i).map(|n| matches!(n.kind, NodeKind::Read { .. }) && self.rect_for(origin, n).contains(p)).unwrap_or(false)
                })
            });
            if let (Some(rid), Some(f)) = (target_read, dropped.first()) {
                let path = f.clone();
                // the Read keeps its mode: still image ("Sequence" box unchecked) or sequence
                let still = matches!(engine.graph.get(rid).map(|n| &n.kind), Some(NodeKind::Read { path: p, .. }) if !p.is_empty() && !adam_engine::is_timeline_read(p));
                // (a RAW it read undeveloped stays so: the Raw node below develops the new one too)
                let was_raw = engine.read_raw_meta(rid).is_some() && matches!(engine.graph.get(rid).map(|n| &n.kind), Some(NodeKind::Read { raw: None, .. }));
                self.notice = Some(match engine.read_file_as(&path, !still) {
                    Ok((src, keep)) => {
                        if let Some(n) = engine.graph.get_mut(rid) {
                            // (the colour space it takes its EXR in stays: nodes below may count on it)
                            let space = n.kind.exr_space().to_string();
                            n.kind = NodeKind::read(src, keep);
                            n.kind.set_exr_space(space);
                            n.name = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| n.name.clone());
                        }
                        engine.settle_raw_read(rid, was_raw);
                        // a video or sRGB image: shown as a player shows it
                        engine.settle_display_space(rid);
                        fill(t("Read: file replaced with {}"), &[&path.display()])
                    }
                    Err(e) => fill(t("{}: {}"), &[&path.display(), &e]),
                });
            }
            let dropped = if target_read.is_some() { Vec::new() } else { dropped };
            let mut created = 0;
            let mut errors = Vec::new();
            let mut workflows = 0;
            for path in &dropped {
                let is_exr = path.extension().map(|e| e.to_string_lossy().eq_ignore_ascii_case("exr")).unwrap_or(false);
                let is_raw = adam_engine::raw::is_raw_path(path);
                // a file an add-on makes tasks of (a ComfyUI workflow): handed to it, and a node
                // running the task once it answers (follow_imports); the window goes on
                let json = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("json"));
                if let Some(program) = crate::workflow_ui::importer(path) {
                    let at = self.to_graph(origin, base) + Vec2::new((created + workflows) as f32 * (NODE_W + 60.0), 0.0);
                    let file = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                    self.notice = Some(fill(t("{}: handed to the add-on {}…"), &[&file, &program.name]));
                    self.pending_imports.push(PendingImport { rx: crate::workflow_ui::import(program, path, ui.ctx()), at, file, scene: engine.scene_session });
                    workflows += 1;
                    continue;
                }
                if json {
                    errors.push(fill(t("{}: a ComfyUI workflow needs the add-on {} (Add-ons > Manage add-ons…)"), &[&path.display(), &crate::workflow_ui::SUGGESTED]));
                    continue;
                }
                if !is_exr && !is_raw && !adam_engine::image_io::is_image_path(path) && !adam_engine::is_video_path(&path.to_string_lossy()) {
                    errors.push(fill(t("{}: EXR, PNG, JPEG, TIFF or camera RAW files only"), &[&path.display()]));
                    continue;
                }
                match engine.read_file(path) {
                    Ok((src, keep)) => {
                        let at = self.to_graph(origin, base) + Vec2::new(created as f32 * (NODE_W + 60.0), 0.0);
                        // a sequence: the name without frame number (Reveal_V01_v03.0001 → Reveal_V01_v03)
                        let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "Read".into());
                        let name = if keep.contains('#') {
                            stem.trim_end_matches(|c: char| c.is_ascii_digit()).trim_end_matches(['.', '_']).to_string()
                        } else {
                            stem
                        };
                        let id = engine.graph.add(&name, NodeKind::read(src, keep), vec![], [at.x - NODE_W * 0.5, at.y]);
                        // a video or sRGB image: shown as a player shows it
                        engine.settle_display_space(id);
                        // a camera RAW: the Read develops it (its RAW section)
                        engine.settle_raw_read(id, false);
                        if created == 0 {
                            self.selection.clear();
                        }
                        self.selection.insert(id);
                        self.selected = Some(id);
                        created += 1;
                    }
                    Err(e) => errors.push(fill(t("{}: {}"), &[&path.display(), &e])),
                }
            }
            if created > 0 || (!errors.is_empty() && workflows == 0) {
                self.notice = Some(if errors.is_empty() {
                    fill(t("{} Read node(s) created by drag and drop"), &[&created])
                } else {
                    fill(t("{} Read node(s) created; {}"), &[&created, &errors.join(t("; "))])
                });
            } else if !errors.is_empty() {
                self.notice = Some(errors.join(t("; ")));
            }
        }

        // --- masks being computed: a progress bar under their Read ---
        if !self.ai_progress.is_empty() {
            let lp = ui.painter_at(rect);
            for (id, frac, label) in &self.ai_progress {
                let Some(n) = engine.graph.get(*id) else { continue };
                let r = self.rect_for(origin, n);
                let bar = Rect::from_min_size(Pos2::new(r.min.x, r.max.y + 6.0), Vec2::new(r.width().max(150.0), 7.0));
                lp.rect_filled(bar, 3.0, Color32::from_black_alpha(170));
                lp.rect_filled(Rect::from_min_size(bar.min, Vec2::new(bar.width() * frac.clamp(0.0, 1.0), bar.height())), 3.0, Color32::from_rgb(110, 200, 120));
                let galley = lp.layout_no_wrap(label.clone(), FontId::proportional(11.0), Color32::from_gray(225));
                let at = Pos2::new(bar.min.x, bar.max.y + 3.0);
                lp.rect_filled(Rect::from_min_size(at, galley.size()).expand(2.0), 2.0, Color32::from_black_alpha(150));
                lp.galley(at, galley, Color32::from_gray(225));
            }
        }

        // --- Adam Corpo: padlock on locked nodes, owner above taken Reads ---
        if !self.locked.is_empty() || !self.shot_tags.is_empty() {
            let lp = ui.painter_at(rect);
            for (&id, _) in &self.locked {
                if let Some(n) = engine.graph.get(id) {
                    let r = self.rect_for(origin, n);
                    lp.rect_filled(r, 4.0, Color32::from_black_alpha(90));
                    lp.text(r.left_top() + Vec2::new(4.0, 2.0), Align2::LEFT_TOP, "🔒", FontId::proportional(11.0), Color32::from_rgb(255, 170, 90));
                }
            }
            for (&id, (owner, mine)) in &self.shot_tags {
                if let Some(n) = engine.graph.get(id) {
                    let r = self.rect_for(origin, n);
                    let (txt, col) = if *mine { (format!("● {owner}"), Color32::from_rgb(110, 220, 120)) } else { (format!("🔒 {owner}"), Color32::from_rgb(255, 170, 90)) };
                    let galley = lp.layout_no_wrap(txt, FontId::proportional(12.0), col);
                    let at = Pos2::new(r.center().x - galley.size().x * 0.5, r.min.y - galley.size().y - 4.0);
                    lp.rect_filled(Rect::from_min_size(at, galley.size()).expand(3.0), 3.0, Color32::from_black_alpha(170));
                    lp.galley(at, galley, col);
                    lp.rect_stroke(r.expand(3.0), 5.0, Stroke::new(1.5, col), StrokeKind::Outside);
                }
            }
        }

        // --- Tab: node search at the cursor ---
        // egui uses Tab to move from one widget to the next: the key gives focus to a
        // button or slider of the panel, and the graph thought it was "typing". We only yield the
        // key to a real text field, and take back the stolen focus.
        let focus = ui.ctx().memory(|m| m.focused());
        let text_focus = focus.map(|f| egui::text_edit::TextEditState::load(ui.ctx(), f).is_some()).unwrap_or(false);
        let tab = ui.input(|i| keys::pressed(i, Act::NodeList));
        // Tab during the right-click list: it closes, the Tab one opens at the cursor
        let from_menu = self.search.as_ref().is_some_and(|s| s.3);
        if tab && (from_menu || (hovered && !text_focus && self.search.is_none())) {
            if let Some(f) = focus {
                ui.ctx().memory_mut(|m| m.surrender_focus(f));
            }
            if let Some(p) = pointer.or(self.search.as_ref().map(|s| s.0)) {
                self.search = Some((p, String::new(), 0, false));
                self.menu_pos = None;
            }
        }
        // ADAM_TEST_NODE_SEARCH=1: the right-click node list open in the graph's corner, once (captures)
        static NS_DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if std::env::var_os("ADAM_TEST_NODE_SEARCH").is_some() && ui.input(|i| i.time) > 9.0 && !NS_DONE.swap(true, std::sync::atomic::Ordering::Relaxed) {
            self.search = Some((rect.left_top() + Vec2::new(60.0, 12.0), String::new(), 2, true));
        }
        if let Some((sp, mut query, mut idx, menu)) = self.search.take() {
            // (the add-ons' tasks join the list as soon as their programs have said them)
            crate::workflow_ui::warm(ui.ctx());
            let catalog = node_catalog(engine);
            let q = query.to_lowercase();
            let matching: Vec<usize> = (0..catalog.len()).filter(|&k| q.is_empty() || (t(catalog[k].0).to_lowercase().contains(&q) || catalog[k].0.to_lowercase().contains(&q))).collect();
            // favorites first, then the others (each group in alphabetical order)
            let is_fav = |k: usize| self.favorites.iter().any(|f| f == catalog[k].0);
            let mut hits: Vec<usize> = matching.iter().copied().filter(|&k| is_fav(k)).collect();
            let nfav = hits.len();
            hits.extend(matching.iter().copied().filter(|&k| !is_fav(k)));
            // toolsets matching the text, after the nodes (rows hits.len()..)
            let tools: Vec<crate::toolsets::Toolset> = self.toolsets.list().iter().filter(|ts| q.is_empty() || ts.name.to_lowercase().contains(&q)).cloned().collect();
            // then the gizmos (rows hits.len() + tools.len()..)
            let gizmos: Vec<crate::toolsets::Toolset> = self.gizmos.list().iter().filter(|gz| q.is_empty() || gz.name.to_lowercase().contains(&q)).cloned().collect();
            let total = hits.len() + tools.len() + gizmos.len();
            let mut chosen_tool: Option<usize> = None;
            let mut chosen_gizmo: Option<usize> = None;
            let (down, up, enter, esc) = ui.input(|i| {
                (
                    i.key_pressed(egui::Key::ArrowDown),
                    i.key_pressed(egui::Key::ArrowUp),
                    i.key_pressed(egui::Key::Enter),
                    i.key_pressed(egui::Key::Escape),
                )
            });
            if down && total > 0 {
                idx = (idx + 1) % total;
            }
            if up && total > 0 {
                idx = (idx + total - 1) % total;
            }
            idx = idx.min(total.saturating_sub(1));
            let mut chosen: Option<usize> = None;
            let mut star: Option<usize> = None;
            // the list scrolls if it goes past the bottom of the window
            let max_h = (ui.ctx().content_rect().max.y - sp.y - 70.0).max(160.0);
            egui::Area::new(ui.id().with("tab_search")).fixed_pos(sp).order(egui::Order::Foreground).show(ui.ctx(), |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.set_min_width(180.0);
                    if menu {
                        crate::guide_ui::label(ui, "Add node");
                    }
                    let te = ui.add(egui::TextEdit::singleline(&mut query).hint_text(t("node…")).desired_width(170.0));
                    te.request_focus();
                    ui.spacing_mut().item_spacing.y = 0.0;
                    egui::ScrollArea::vertical().max_height(max_h).auto_shrink([false, true]).show_gutter(ui, |ui| {
                        for (row, &k) in hits.iter().enumerate() {
                            if row == nfav && nfav > 0 {
                                ui.add_space(3.0);
                                ui.separator();
                                ui.add_space(3.0);
                            }
                            let (r, star_hit) = node_row_fav(ui, t(catalog[k].0), row == idx, row, row < nfav, kind_color(&catalog[k].1));
                            if row == idx && (down || up) {
                                r.scroll_to_me(None);
                            }
                            if star_hit {
                                star = Some(k);
                            } else if r.clicked() {
                                chosen = Some(k);
                            }
                        }
                        if !tools.is_empty() {
                            ui.add_space(3.0);
                            ui.separator();
                            crate::guide_ui::label(ui, "Toolsets");
                            for (j, ts) in tools.iter().enumerate() {
                                let row = hits.len() + j;
                                let r = node_row(ui, &format!("▣ {}", ts.name), row == idx, row);
                                if row == idx && (down || up) {
                                    r.scroll_to_me(None);
                                }
                                if r.clicked() {
                                    chosen_tool = Some(j);
                                }
                            }
                        }
                        if !gizmos.is_empty() {
                            ui.add_space(3.0);
                            ui.separator();
                            crate::guide_ui::label(ui, "Gizmos");
                            for (j, gz) in gizmos.iter().enumerate() {
                                let row = hits.len() + tools.len() + j;
                                let r = node_row(ui, &format!("◈ {}", gz.name), row == idx, row);
                                if row == idx && (down || up) {
                                    r.scroll_to_me(None);
                                }
                                if r.clicked() {
                                    chosen_gizmo = Some(j);
                                }
                            }
                        }
                    });
                    ui.weak(t("☆ at the end of a line: add to / remove from favorites"));
                    if total == 0 {
                        ui.weak(t("no nodes"));
                    }
                    // right-click on the background: the thumbnails' switch too (Alt+T)
                    if menu {
                        ui.add_space(3.0);
                        ui.separator();
                        let mut on = self.thumbs_on;
                        ui.horizontal(|ui| {
                            if crate::guide_ui::checkbox(ui, &mut on, "Show thumbnails").clicked() {
                                self.toggle_thumbs = true;
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| ui.weak(keys::menu_label(Act::Thumbnails)));
                        });
                    }
                });
            });
            if let Some(k) = star {
                let name = catalog[k].0;
                if let Some(i) = self.favorites.iter().position(|f| f == name) {
                    self.favorites.remove(i);
                } else {
                    self.favorites.push(name.to_string());
                }
                self.favorites_changed = true;
            }
            if enter && chosen.is_none() && chosen_tool.is_none() && chosen_gizmo.is_none() {
                if idx < hits.len() {
                    chosen = hits.get(idx).copied();
                } else if idx - hits.len() < tools.len() {
                    chosen_tool = Some(idx - hits.len());
                } else if idx - hits.len() - tools.len() < gizmos.len() {
                    chosen_gizmo = Some(idx - hits.len() - tools.len());
                }
            }
            if let Some(j) = chosen_gizmo {
                // a gizmo: its group with its top-left corner at the cursor
                let at = self.to_graph(origin, sp);
                crate::groups_ui::insert_gizmo(self, engine, &gizmos[j], [at.x, at.y]);
            } else if let Some(j) = chosen_tool {
                // a toolset: pasted with its top-left corner at the cursor
                let at = self.to_graph(origin, sp);
                self.insert_toolset(engine, &tools[j], [at.x, at.y]);
            } else if let Some(k) = chosen {
                let kind = catalog[k].1.clone();
                // Tab: connected after the selection (Shift+Enter: as a new branch of it,
                // Ctrl+Enter: in its place); right click: placed at the cursor
                let how = if menu || self.link_to.is_some() {
                    layout::CreateAs::Below
                } else {
                    ui.input(|i| if i.modifiers.command { layout::CreateAs::Replace } else if i.modifiers.shift { layout::CreateAs::Branch } else { layout::CreateAs::Below })
                };
                if how == layout::CreateAs::Below {
                    self.create_node(engine, origin, kind, sp, !menu);
                } else {
                    self.create_as(engine, origin, kind, how, sp);
                }
                // input wire dropped in empty space: the new node connects to it
                if let (Some((to, slot)), Some(new)) = (self.link_to.take(), self.selected) {
                    if new != to {
                        engine.graph.connect(new, to, slot);
                    }
                }
            } else if !esc {
                self.search = Some((sp, query, idx, menu));
            }
        }

        // --- Ctrl+F: find a node by name, label or type ---
        if !typing && hovered && ui.input(|i| keys::pressed(i, Act::FindNode)) {
            self.find = Some(Find::default());
        }
        let mut continue_find = true;
        if let Some(mut find) = self.find.take() {
            let field = ui.id().with("find_text");
            // the field has the keyboard: it takes it when the box opens, and back after Enter
            // or a button (egui's field lets go on Enter); a knob or the label field clicked
            // meanwhile keeps it, and the box closes
            let (focused, elsewhere) = ui.ctx().memory(|m| (m.has_focus(field), m.focused().is_some_and(|f| f != field)));
            if find.opened && elsewhere {
                continue_find = false;
            }
            let matches = find_matches(&engine.graph, &find.query);
            let (enter, down, up, shift, esc) = ui.input(|i| {
                (
                    i.key_pressed(egui::Key::Enter),
                    i.key_pressed(egui::Key::ArrowDown),
                    i.key_pressed(egui::Key::ArrowUp),
                    i.modifiers.shift,
                    i.key_pressed(egui::Key::Escape),
                )
            });
            // a changed text: its first match; Enter / Shift+Enter (or the arrows): the next /
            // previous one, each selected and centred like a node reached from the viewer
            let mut step: Option<bool> = None;
            if find.query != find.shown {
                find.shown = find.query.clone();
                find.idx = 0;
                if let Some(&id) = matches.first() {
                    self.focus_node(id);
                }
            } else if focused && (enter || down || up) {
                step = Some(up || (enter && shift));
            }
            let at = Pos2::new(rect.max.x - 12.0, rect.min.y + 12.0);
            egui::Area::new(ui.id().with("find_node")).fixed_pos(at).pivot(Align2::RIGHT_TOP).order(egui::Order::Foreground).show(ui.ctx(), |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        crate::guide_ui::label(ui, "Find");
                        ui.add(egui::TextEdit::singleline(&mut find.query).id(field).hint_text(t("name, label or type…")).desired_width(180.0));
                        if matches.is_empty() {
                            if !find.query.trim().is_empty() {
                                ui.weak(t("no match"));
                            }
                        } else {
                            ui.weak(format!("{} / {}", find.idx.min(matches.len() - 1) + 1, matches.len()));
                        }
                        if ui.small_button("▲").on_hover_text(t("Previous (Shift+Enter)")).clicked() {
                            step = Some(true);
                        }
                        if ui.small_button("▼").on_hover_text(t("Next (Enter)")).clicked() {
                            step = Some(false);
                        }
                    });
                });
            });
            if let (Some(back), false) = (step, matches.is_empty()) {
                let n = matches.len();
                find.idx = if back { (find.idx.min(n - 1) + n - 1) % n } else { (find.idx + 1) % n };
                self.focus_node(matches[find.idx]);
            }
            if !find.opened || step.is_some() {
                ui.ctx().memory_mut(|m| m.request_focus(field));
            }
            find.opened = true;
            if esc {
                // the field gives its focus back to the graph
                if focused {
                    ui.ctx().memory_mut(|m| m.surrender_focus(field));
                }
            } else if continue_find {
                self.find = Some(find);
            }
        }
        ui.data_mut(|d| d.insert_temp(egui::Id::new(SEARCH_OPEN), self.search.is_some() || self.menu_pos.is_some()));
        if self.search.is_none() {
            self.link_to = None;
        }
        self.toolset_windows(ui.ctx(), engine);
        self.nav_windows(ui, engine, origin);
        crate::links_ui::shot_dialog(ui.ctx(), self, engine);
        self.overview(ui, engine, rect, origin);
        // inside a group: the way back up, and its frame
        crate::groups_ui::breadcrumb(self, ui, engine, rect);
    }

    /// Overview at the bottom right: the whole graph in miniature and the screen
    /// frame, when nodes go off screen. Click: centers the view there; drag: moves it.
    fn overview(&mut self, ui: &mut egui::Ui, engine: &Engine, rect: Rect, origin: Pos2) {
        if !self.style.overview {
            self.overview_lock = None;
            return;
        }
        let ids: Vec<usize> = self.view_ids(engine);
        let rects: Vec<(usize, Rect)> = ids.iter().filter_map(|&i| engine.graph.get(i).map(|n| (i, self.rect_for(origin, n)))).collect();
        let Some(nodes) = rects.iter().map(|r| r.1).reduce(|a, b| a.union(b)) else { return };
        if self.overview_lock.is_none() && rect.contains_rect(nodes) {
            return;
        }
        // in graph coordinates; frame frozen during a drag (otherwise it moves under the mouse)
        let g = |p: Pos2| self.to_graph(origin, p).to_pos2();
        let z = self.zoom;
        let (world, s) = self.overview_lock.unwrap_or_else(|| {
            let world = Rect::from_min_max(g(nodes.min), g(nodes.max)).union(Rect::from_min_max(g(rect.min), g(rect.max))).expand(40.0 / z);
            (world, (220.0 / world.width()).min(140.0 / world.height()))
        });
        let size = world.size() * s;
        let mm = Rect::from_min_size(rect.max - size - Vec2::splat(12.0), size);
        let to_mm = |p: Pos2| mm.min + (g(p) - world.min) * s;
        let painter = ui.painter_at(rect);
        // the overview in the theme: a raised group, its frame in line
        let look = crate::gear_theme::look();
        // Gear: a `raised` card with the groups' corners (the interface's choice; it was 12
        // whatever the choice), nodes as small pills of their colour, the frame in the accent
        painter.rect_filled(mm.expand(8.0), look.radius_group, look.pal.raised);
        // wires, then nodes in their color
        for &(i, r) in &rects {
            let Some(n) = engine.graph.get(i) else { continue };
            for src in n.inputs.iter().flatten() {
                if let Some(sr) = rects.iter().find(|x| x.0 == *src) {
                    painter.line_segment([to_mm(sr.1.center()), to_mm(r.center())], Stroke::new(1.0, look.pal.ink_muted));
                }
            }
        }
        for &(i, r) in &rects {
            let Some(n) = engine.graph.get(i) else { continue };
            let col = if n.kind == NodeKind::Dot { Color32::from_gray(150) } else { n.color.map(|c| Color32::from_rgb(c[0], c[1], c[2])).unwrap_or_else(|| kind_color(&n.kind)) };
            let m = Rect::from_min_max(to_mm(r.min), to_mm(r.max));
            let m = Rect::from_center_size(m.center(), m.size().max(Vec2::splat(2.0)));
            let m = Rect::from_center_size(m.center(), Vec2::new(m.width().max(6.0), m.height().clamp(3.0, 6.0)));
            painter.rect_filled(m, 255, if self.selection.contains(&i) { look.pal.signal } else { col });
        }
        let view = Rect::from_min_max(to_mm(rect.min), to_mm(rect.max)).intersect(mm);
        painter.rect_stroke(view, 4, Stroke::new(1.0, look.pal.accent), egui::StrokeKind::Inside);
        let resp = ui.interact(mm.expand(3.0), ui.id().with("overview"), Sense::click_and_drag());
        if resp.drag_started() {
            self.overview_lock = Some((world, s));
        }
        if resp.dragged() {
            // the frame follows the mouse: the view moves by as much at graph scale
            self.pan -= resp.drag_delta() / s * z;
        } else if resp.clicked() {
            if let Some(p) = resp.interact_pointer_pos() {
                let wp = world.min + (p - mm.min) / s;
                self.pan += rect.center() - self.to_screen(origin, [wp.x, wp.y]);
            }
        }
        if !ui.input(|i| i.pointer.primary_down()) {
            self.overview_lock = None;
        }
    }

    /// Inserts a toolset with its top-left corner at `at` (graph coordinates), like a paste: a
    /// single selected node feeds its first nodes. The inserted nodes become the selection, and are
    /// returned (none: the notice says why).
    pub(crate) fn insert_toolset(&mut self, engine: &mut Engine, ts: &crate::toolsets::Toolset, at: [f32; 2]) -> Vec<usize> {
        let text = match crate::toolsets::read(ts) {
            Ok(text) => text,
            Err(e) => {
                self.notice = Some(fill(t("Toolset {}: {}"), &[&ts.name, &e]));
                return Vec::new();
            }
        };
        let attach = if self.selection.len() <= 1 { self.selected } else { None };
        match engine.graph.paste_nodes(&text, at, attach) {
            Some(new) => {
                if new.iter().any(|&i| matches!(engine.graph.get(i).map(|n| &n.kind), Some(NodeKind::Read { .. }))) {
                    engine.resolve_reads();
                }
                self.selection = new.iter().copied().collect();
                self.selected = new.last().copied();
                self.acted = true;
                self.notice = Some(fill(t("Toolset {}: {} node(s) inserted"), &[&ts.name, &new.len()]));
                new
            }
            None => {
                self.notice = Some(fill(t("Toolset {}: the file holds no Gear Comp nodes"), &[&ts.name]));
                Vec::new()
            }
        }
    }

    /// Where the Node menu puts what it adds (screen point): under the selected node, else at the
    /// center of the view. What connects to the selected node is then lined up with it
    /// (`create_node`, `put_under`).
    fn menu_place(&self, engine: &Engine, origin: Pos2, rect: Rect) -> Pos2 {
        let sel = self.selected.and_then(|s| engine.graph.get(s));
        sel.map(|n| self.to_screen(origin, [n.pos[0] + NODE_W * 0.5, n.pos[1] + self.body_h(n) + 50.0])).unwrap_or(rect.center())
    }

    /// The place, under node `n`, of the node that follows it.
    fn place_under(&self, n: &adam_engine::Node) -> Vec2 {
        Vec2::new(n.pos[0], n.pos[1] + self.body_h(n) + 70.0)
    }

    /// The nodes `new`, just inserted together by the Node menu while `prev` was selected, moved as
    /// one so that their entry is where `create_node` puts a node under `prev`, which makes room
    /// for them the same way. The entry is the topmost node whose main input none of them feeds
    /// (a toolset's is connected to `prev`), masks apart: they are beside the stream, not in it.
    pub(crate) fn put_under(&self, engine: &mut Engine, prev: Option<usize>, new: &[usize]) {
        let Some((prev, mut to)) = prev.and_then(|p| Some((p, self.place_under(engine.graph.get(p)?)))) else { return };
        // (the nodes inside an inserted group keep their places in it)
        let new: Vec<usize> = new.iter().copied().filter(|&i| self.in_view(engine, i)).collect();
        let g = &mut engine.graph;
        let is_entry = |n: &&adam_engine::Node| {
            let fed = n.inputs.get(n.kind.main_input()).copied().flatten().is_some_and(|s| new.contains(&s));
            !fed && !n.kind.input_names().is_empty() && !pure_mask(&n.kind)
        };
        let by_place = |a: &&adam_engine::Node, b: &&adam_engine::Node| a.pos[1].total_cmp(&b.pos[1]).then(a.pos[0].total_cmp(&b.pos[0]));
        let Some(entry) = new.iter().filter_map(|&i| g.get(i)).filter(is_entry).min_by(by_place) else { return };
        if entry.kind == NodeKind::Dot {
            to.x += NODE_W * 0.5; // a Dot is positioned by its center
        }
        let by = to - Vec2::new(entry.pos[0], entry.pos[1]);
        for &i in &new {
            if let Some(n) = g.get_mut(i) {
                n.pos = [n.pos[0] + by.x, n.pos[1] + by.y];
            }
        }
        let fed = readers(g, prev, &new);
        make_room(g, &new, &fed);
    }

    /// The toolset windows: name of the selection being saved, list of the user's toolsets.
    fn toolset_windows(&mut self, ctx: &egui::Context, engine: &Engine) {
        let Some(win) = self.toolset_win.as_mut() else { return };
        let mut open = true;
        let mut close = false;
        match win {
            ToolsetWin::Save { name, ids, error } => {
                crate::guide_ui::floating(ctx, egui::Window::new(t("Save selection as toolset")).id(egui::Id::new("toolset_save")), [320.0, 140.0]).open(&mut open).collapsible(false).resizable(false).show(ctx, |ui| {
                    ui.label(fill(t("{} nodes to save"), &[&ids.len()])).on_hover_text(fill(t("Saved in {}"), &[&self.toolsets.user_dir().display()]));
                    let r = ui.add(egui::TextEdit::singleline(name).hint_text(t("toolset name")).desired_width(260.0));
                    r.request_focus();
                    let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    let exists = crate::toolsets::valid_name(name).is_some_and(|n| self.toolsets.list().iter().any(|ts| ts.is_users() && ts.name.eq_ignore_ascii_case(&n)));
                    if exists {
                        ui.colored_label(ui.visuals().warn_fg_color, t("A toolset of this name exists: saving replaces it."));
                    }
                    if !error.is_empty() {
                        ui.colored_label(ui.visuals().error_fg_color, crate::i18n::t_dyn(error));
                    }
                    ui.horizontal(|ui| {
                        if crate::guide_ui::button(ui, "Save").clicked() || enter {
                            match engine.graph.copy_nodes(ids).ok_or_else(|| t("nothing to save").to_string()).and_then(|text| self.toolsets.save(name, &text, true)) {
                                Ok(_) => {
                                    self.notice = Some(fill(t("Toolset {} saved"), &[&name.trim()]));
                                    close = true;
                                }
                                Err(e) => *error = e,
                            }
                        }
                        if crate::guide_ui::button(ui, "Cancel").clicked() {
                            close = true;
                        }
                    });
                });
            }
            ToolsetWin::Manage { editing, error } => {
                crate::guide_ui::floating(ctx, egui::Window::new(t("Toolsets")).id(egui::Id::new("toolset_manage")), [360.0, 300.0]).open(&mut open).collapsible(false).show(ctx, |ui| {
                    ui.weak(fill(t("Yours: {}"), &[&self.toolsets.user_dir().display()]));
                    let list = self.toolsets.list().to_vec();
                    if list.is_empty() {
                        ui.weak(t("No toolsets yet: select nodes, then Node > Toolsets > Save selection as toolset…"));
                    }
                    let mut act: Option<Result<(), String>> = None;
                    egui::Grid::new("toolset_grid").num_columns(3).striped(true).show(ui, |ui| {
                        for ts in &list {
                            match editing.as_mut().filter(|(old, _)| *old == ts.name && ts.is_users()) {
                                Some((old, new)) => {
                                    let r = ui.add(egui::TextEdit::singleline(new).desired_width(200.0));
                                    r.request_focus();
                                    if crate::guide_ui::small_button(ui, "Rename").clicked()
                                        || (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                                    {
                                        act = Some(self.toolsets.rename(old, new));
                                    }
                                    if crate::guide_ui::small_button(ui, "Cancel").clicked() {
                                        act = Some(Ok(()));
                                    }
                                }
                                None => {
                                    ui.label(&ts.name);
                                    let given = match &ts.origin {
                                        crate::toolsets::Origin::User => None,
                                        crate::toolsets::Origin::Studio => Some(t("studio (read only)").to_string()),
                                        crate::toolsets::Origin::Addon(addon) => Some(fill(t("add-on {} (read only)"), &[addon])),
                                    };
                                    if let Some(given) = given {
                                        ui.weak(given);
                                        ui.label("");
                                    } else {
                                        if crate::guide_ui::small_button(ui, "Rename…").clicked() {
                                            *editing = Some((ts.name.clone(), ts.name.clone()));
                                        }
                                        if crate::guide_ui::small_button(ui, "Delete toolset").clicked() {
                                            act = Some(self.toolsets.delete(&ts.name));
                                        }
                                    }
                                }
                            }
                            ui.end_row();
                        }
                    });
                    match act {
                        Some(Ok(())) => {
                            *editing = None;
                            error.clear();
                        }
                        Some(Err(e)) => *error = e,
                        None => {}
                    }
                    if !error.is_empty() {
                        ui.colored_label(ui.visuals().error_fg_color, crate::i18n::t_dyn(error));
                    }
                    if crate::guide_ui::button(ui, "Open the folder").clicked() {
                        let d = self.toolsets.user_dir().to_path_buf();
                        let _ = std::fs::create_dir_all(&d);
                        adam_core::platform::open_path(&d);
                    }
                });
            }
        }
        crate::guide_ui::close_on_esc(ctx, &mut open);
        if !open || close {
            self.toolset_win = None;
        }
    }

    /// Creates a node. With a node selected: connected after it, and (for Tab)
    /// placed below and inserted in the existing stream. A Cryptomatte created with a Grade
    /// or a Merge selected is placed to its right and connects to its mask.
    pub(crate) fn create_node(&mut self, engine: &mut Engine, origin: Pos2, kind: NodeKind, screen: Pos2, insert_below: bool) {
        let mut kind = kind;
        // new Light Mix: one light per light pass of the selected node's render
        if let (NodeKind::LightMix(lp), Some(s)) = (&mut kind, self.selected) {
            if lp.lights.is_empty() {
                let names: Vec<String> = engine.graph.layers(s, &engine.sources).into_iter().map(|l| l.name).collect();
                **lp = adam_engine::LightMixParams::from_layers(&names);
            }
        }
        // new Flare: A slightly off-center, B at the center (like GearFlare), the streak is visible right away
        if let NodeKind::Flare(fp) = &mut kind {
            if fp.hotspot == fp.aim {
                let (w, h) = engine.graph.project_size(&engine.sources);
                fp.hotspot = [w as f32 * 0.68, h as f32 * 0.38];
                fp.aim = [w as f32 * 0.5, h as f32 * 0.5];
            }
        }
        // new Ramp: vertical gradient from the top (1) to the middle (0), like a graduated sky filter
        // Constant: in the selected node's format (otherwise the project's)
        if let (NodeKind::Constant(cp), Some(s)) = (&mut kind, self.selected) {
            if cp.width == 0 {
                let (w, h) = engine.graph.size(s, &engine.sources);
                if w > 1 && h > 1 {
                    cp.width = w;
                    cp.height = h;
                }
            }
        }
        if let NodeKind::Ramp(rp) = &mut kind {
            if rp.p0 == rp.p1 {
                let (w, h) = engine.graph.project_size(&engine.sources);
                rp.p1 = [w as f32 * 0.5, h as f32 * 0.15];
                rp.p0 = [w as f32 * 0.5, h as f32 * 0.55];
            }
        }
        let mut pos = self.to_graph(origin, screen);
        let sel = self.selected.and_then(|s| engine.graph.get(s).map(|n| (s, n.clone())));
        let mut inputs = if kind.input_names().is_empty() { vec![] } else { vec![self.selected] };
        let mut mask_target: Option<(usize, usize)> = None;
        let mut insert_after: Option<usize> = None;
        if let Some((sid, sn)) = &sel {
            let crypto_as_mask =
                matches!(kind, NodeKind::Cryptomatte { .. } | NodeKind::Roto { .. } | NodeKind::Ramp(_) | NodeKind::Mask(_) | NodeKind::RampP(_) | NodeKind::DataMask(_))
                    && sn.kind.input_names().contains(&"mask");
            if crypto_as_mask {
                let slot = sn.kind.input_names().iter().position(|x| *x == "mask").unwrap();
                pos = Vec2::new(sn.pos[0] + NODE_W + 80.0, sn.pos[1]);
                // Cryptomatte, Mask, DataMask, Ramp_P: read the node's image (IDs, colors, P pass); Roto:
                // without input, alpha = the shapes alone
                inputs = if matches!(kind, NodeKind::Roto { .. } | NodeKind::Ramp(_)) {
                    vec![None]
                } else {
                    vec![sn.inputs.get(sn.kind.main_input()).copied().flatten()]
                };
                mask_target = Some((*sid, slot));
                if let NodeKind::RampP(rp) = &mut kind {
                    rp.matte = true;
                }
            } else if insert_below && !kind.input_names().is_empty() && !pure_mask(&kind) {
                // (a mask node is never inserted in the stream: its output goes to a mask)
                pos = self.place_under(sn);
                insert_after = Some(*sid);
            }
        }
        if kind == NodeKind::Dot {
            pos += Vec2::new(NODE_W * 0.5, 0.0); // a Dot is positioned by its center
        }
        // main input of the new node = the selected node (B for a Merge)
        let main = kind.main_input();
        if !inputs.is_empty() && main != 0 {
            let src = inputs[0];
            inputs = vec![None; main + 1];
            inputs[main] = src;
        }
        let count = engine.graph.ids().count();
        // an Add-on Task is named after its task (Deblur3), not the kind
        let base = crate::workflow_ui::node_base_name(&kind).or_else(|| crate::ofx_ui::node_base_name(&kind)).unwrap_or_else(|| kind.label().to_string());
        let name = format!("{}{}", base, count + 1);
        let id = engine.graph.add(&name, kind, inputs, [pos.x, pos.y]);
        if let Some((sid, slot)) = mask_target {
            engine.graph.connect(id, sid, slot);
        }
        // insertion in the stream: everything that followed the selected node follows the
        // new one, including mask inputs (a Roto placed under a Cryptomatte takes over the Grade's mask)
        if let Some(prev) = insert_after {
            let fed = readers(&engine.graph, prev, &[id]);
            for &o in &fed {
                if let Some(on) = engine.graph.get_mut(o) {
                    for inp in on.inputs.iter_mut().filter(|i| **i == Some(prev)) {
                        *inp = Some(id);
                    }
                }
            }
            make_room(&mut engine.graph, &[id], &fed);
        }
        self.selected = Some(id);
        self.selection.clear();
        self.selection.insert(id);
    }
}

/// The nodes, `new` ones apart, that read the image of `prev` (any of their inputs).
fn readers(graph: &adam_engine::Graph, prev: usize, new: &[usize]) -> Vec<usize> {
    graph.ids().filter(|i| !new.contains(i) && graph.get(*i).is_some_and(|n| n.inputs.contains(&Some(prev)))).collect()
}

/// The nodes `fed` by the one the `new` nodes were put under move down when they are in the way,
/// just below the new ones; the rest of the tree stays where it is.
fn make_room(graph: &mut adam_engine::Graph, new: &[usize], fed: &[usize]) {
    let (mut min, mut max) = ([f32::MAX; 2], [f32::MIN; 2]);
    for n in new.iter().filter_map(|&i| graph.get(i)) {
        for k in 0..2 {
            min[k] = min[k].min(n.pos[k]);
            max[k] = max[k].max(n.pos[k]);
        }
    }
    let below = max[1] + NODE_H + 70.0;
    for &o in fed {
        if let Some(on) = graph.get_mut(o) {
            let [x, y] = on.pos;
            if x > min[0] - NODE_W && x < max[0] + NODE_W && y > min[1] - NODE_H && y < below {
                on.pos[1] = below;
            }
        }
    }
}

/// Nodes offered by the menu and by the Tab search.
/// Do segments [a, b] and [c, d] intersect?
fn segments_cross(a: Pos2, b: Pos2, c: Pos2, d: Pos2) -> bool {
    let cross = |o: Pos2, p: Pos2, q: Pos2| (p - o).x * (q - o).y - (p - o).y * (q - o).x;
    let (d1, d2) = (cross(c, d, a), cross(c, d, b));
    let (d3, d4) = (cross(a, b, c), cross(a, b, d));
    (d1 > 0.0) != (d2 > 0.0) && (d3 > 0.0) != (d4 > 0.0)
}

/// Does a text field have focus? (A clicked button or slider also keeps focus
/// in egui, but must not block shortcuts.) Or is a window open that keeps the keyboard to itself?
pub fn text_field_focused(ctx: &egui::Context) -> bool {
    let open = |id: &str| ctx.data(|d| d.get_temp::<bool>(egui::Id::new(id)).unwrap_or(false));
    open(SEARCH_OPEN) || open(crate::score_mixer::OPEN) || typing_in_field(ctx)
}

/// A text field proper has the focus: what the review score mixer asks for its own keys, the rest
/// of Gear Comp's waiting while it is open.
pub fn typing_in_field(ctx: &egui::Context) -> bool {
    ctx.memory(|m| m.focused()).map(|f| egui::text_edit::TextEditState::load(ctx, f).is_some()).unwrap_or(false)
}

/// Node creation menu open (seen by shortcuts across Gear Comp: viewer, menus…).
const SEARCH_OPEN: &str = "adam_node_search_open";

/// The nodes a Find text (Ctrl+F) matches: part of the name, the label or the type (as the
/// Properties panel titles it, in either language), whatever the case; none for an empty text.
/// Top to bottom, then left to right, so that Enter walks down the tree.
pub fn find_matches(graph: &adam_engine::Graph, query: &str) -> Vec<usize> {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return Vec::new();
    }
    let mut found: Vec<(f32, f32, usize)> = graph
        .ids()
        .filter_map(|i| {
            let n = graph.get(i)?;
            let hit = n.name.to_lowercase().contains(&q)
                || n.label.to_lowercase().contains(&q)
                || adam_engine::agent::node_type(n).to_lowercase().contains(&q)
                || crate::workflow_ui::type_name(&n.kind).to_lowercase().contains(&q);
            hit.then_some((n.pos[1], n.pos[0], i))
        })
        .collect();
    found.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    found.into_iter().map(|x| x.2).collect()
}

/// `text` cut with an ellipsis to fit `width` in `font` (a node's label in its body): one layout
/// of a single row that overflows into the ellipsis, not one per character removed.
fn fit_text(painter: &egui::Painter, text: &str, font: &FontId, width: f32) -> String {
    let mut job = egui::text::LayoutJob::simple_singleline(text.to_string(), font.clone(), Color32::WHITE);
    job.wrap = egui::text::TextWrapping { max_width: width, max_rows: 1, break_anywhere: true, overflow_character: Some('…') };
    let galley = painter.layout_job(job);
    galley.rows.first().map(|r| r.glyphs.iter().map(|g| g.chr).collect()).unwrap_or_default()
}

/// A key's node that the catalogue lacks: the name of an add-on's task whose program has not said
/// its tasks yet. Starts the programs, and gives what to tell the user (nothing without add-ons).
fn not_yet(ctx: &egui::Context, name: &str) -> Option<String> {
    crate::workflow_ui::offered().then(|| {
        crate::workflow_ui::warm(ctx);
        fill(t("{}: not in the list of nodes yet, press again in a moment"), &[&name])
    })
}

/// Catalog names (Node menu).
pub fn catalog_names(engine: &Engine) -> Vec<&'static str> {
    node_catalog(engine).into_iter().map(|(n, _)| n).collect()
}

/// The built-in node names of the catalogue: what the name of an add-on's task must not clash
/// with.
pub fn builtin_catalog_names(engine: &Engine) -> Vec<&'static str> {
    adam_render::catalog::builtin(engine).into_iter().map(|(n, _)| n).collect()
}

/// The catalog offered to the agent, in the window or without one (`--agent`): the types of the Node
/// menu, the Read created without a file.
pub fn agent_catalog(engine: &Engine) -> adam_engine::agent::Catalog {
    adam_render::catalog::with_reads(node_catalog(engine))
}

/// The catalog, in alphabetical order (of displayed names, in the interface language).
fn node_catalog(engine: &Engine) -> Vec<(&'static str, NodeKind)> {
    let mut v = adam_render::catalog::builtin(engine);
    // the add-ons' tasks, one entry each
    {
        let taken: Vec<&str> = v.iter().map(|(n, _)| *n).collect();
        v.extend(crate::workflow_ui::catalog_entries(&taken));
    }
    // the OpenFX plug-ins found (a plug-in named like a node or a task gets a suffix)
    {
        let taken: Vec<&str> = v.iter().map(|(n, _)| *n).collect();
        v.extend(crate::ofx_ui::catalog_entries(&taken));
    }
    v.sort_by_cached_key(|(n, _)| t(n).to_lowercase());
    v
}

/// Row of the node lists (Tab search, right-click menu): no frame, the theme's two list greys in
/// turn (`surface`, then the list's own `raised`), the accent with `on_accent` on hover or selection.
fn node_row(ui: &mut egui::Ui, label: &str, selected: bool, row: usize) -> egui::Response {
    node_row_chip(ui, label, selected, row, None)
}

/// [`node_row`] with the node's colour in the graph as a small square before its name: the list
/// reads by colour as the graph does (greens grade, blues filter, purples merge…).
fn node_row_chip(ui: &mut egui::Ui, label: &str, selected: bool, row: usize, chip: Option<Color32>) -> egui::Response {
    let pal = crate::gear_theme::look().pal;
    let h = 20.0;
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), h), egui::Sense::click());
    let bg = if selected || resp.hovered() {
        pal.accent
    } else if row % 2 == 0 {
        pal.surface
    } else {
        pal.raised
    };
    ui.painter().rect_filled(rect, 0.0, bg);
    let col = if selected || resp.hovered() { pal.on_accent } else { pal.ink };
    let mut x = 6.0;
    if let Some(c) = chip {
        ui.painter().rect_filled(Rect::from_center_size(rect.left_center() + egui::vec2(x + 5.0, 0.0), egui::vec2(10.0, 10.0)), 2.0, c);
        x += 16.0;
    }
    ui.painter().text(rect.left_center() + egui::vec2(x, 0.0), egui::Align2::LEFT_CENTER, label, egui::TextStyle::Button.resolve(ui.style()), col);
    resp
}

/// Node row with its favorite star on the right: (click on the row, click on the star).
fn node_row_fav(ui: &mut egui::Ui, label: &str, selected: bool, row: usize, fav: bool, chip: Color32) -> (egui::Response, bool) {
    let resp = node_row_chip(ui, label, selected, row, Some(chip));
    let star = Rect::from_min_max(egui::pos2(resp.rect.max.x - 24.0, resp.rect.min.y), resp.rect.max);
    let over_star = resp.hover_pos().is_some_and(|p| star.contains(p));
    if fav || resp.hovered() {
        // a favorite's star: gold on the list's greys, `on_accent` on the lit row (gold on the
        // accent is 1.5:1); the empty star only shows on the lit row
        let pal = crate::gear_theme::look().pal;
        let lit = resp.hovered() || selected;
        let col = if fav && !lit {
            if crate::gear_theme::look().dark { Color32::from_rgb(255, 200, 60) } else { Color32::from_rgb(150, 105, 0) }
        } else if fav || over_star {
            pal.on_accent
        } else {
            pal.on_accent.gamma_multiply(0.6)
        };
        ui.painter().text(star.center(), egui::Align2::CENTER_CENTER, if fav { "★" } else { "☆" }, egui::TextStyle::Button.resolve(ui.style()), col);
    }
    let star_clicked = resp.clicked() && resp.interact_pointer_pos().is_some_and(|p| star.contains(p));
    (resp, star_clicked)
}

/// Node settings back to those of a fresh node of the same type (Reset at the top of the
/// panel). What the node is about stays: its file, its USD scene and part, its program…
/// None: nothing to reset (a file, a drawing, a track, a matte: its content is the node).
pub fn reset_kind(engine: &Engine, kind: &NodeKind) -> Option<NodeKind> {
    if matches!(
        kind,
        NodeKind::Read { .. }
            | NodeKind::Write { .. }
            | NodeKind::Dot
            | NodeKind::Scene
            | NodeKind::Roto { .. }
            | NodeKind::RotoPaint { .. }
            | NodeKind::Cryptomatte { .. }
            | NodeKind::Tracker(_)
            | NodeKind::PlanarTracker(_)
            | NodeKind::CameraTracker(_)
            | NodeKind::Mask(_)
            | NodeKind::GridWarp(_)
            | NodeKind::Camera(_)
            | NodeKind::ReadGeo(_)
            | NodeKind::JoinViews(_)
    ) {
        return None;
    }
    // its task stays, at that task's own defaults
    if let NodeKind::Workflow(wp) = kind {
        return Some(NodeKind::Workflow(Box::new(crate::workflow_ui::at_defaults(wp))));
    }
    const KEEP: [&str; 14] = ["usd", "uv_set", "layer", "selection", "p_layer", "path", "file", "prims", "program", "op", "animate_grain", "hotspot", "aim", "source"];
    let same = |k: &NodeKind| match (k, kind) {
        (NodeKind::ColorOp(a), NodeKind::ColorOp(b)) => a.op == b.op,
        (NodeKind::DigitalFilm(a), NodeKind::DigitalFilm(b)) => a.grain_only == b.grain_only,
        // one OCIO node, four catalogue entries: compared with the entry of its mode
        (NodeKind::Ocio(a), NodeKind::Ocio(b)) => a.mode == b.mode,
        _ => std::mem::discriminant(k) == std::mem::discriminant(kind),
    };
    let def = node_catalog(engine).into_iter().map(|(_, k)| k).find(same)?;
    let (Ok(mut d), Ok(c)) = (serde_json::to_value(&def), serde_json::to_value(kind)) else { return Some(def) };
    // externally tagged: {"Variant": {fields}}
    if let (Some(dm), Some(cm)) = (d.as_object_mut(), c.as_object()) {
        for (var, dv) in dm.iter_mut() {
            if let (Some(df), Some(cf)) = (dv.as_object_mut(), cm.get(var).and_then(|v| v.as_object())) {
                for k in KEEP {
                    if let Some(v) = cf.get(k) {
                        df.insert(k.to_string(), v.clone());
                    }
                }
            }
        }
    }
    serde_json::from_value(d).ok().or(Some(def))
}

/// Settings of a node that differ from a fresh node of the same type ("name: value (default)").
pub fn node_changes(engine: &Engine, id: usize) -> Vec<String> {
    let Some(n) = engine.graph.get(id) else { return Vec::new() };
    let mut out = Vec::new();
    if n.disabled {
        out.push(t("bypass").to_string());
    }
    if let NodeKind::Read { path, .. } = &n.kind {
        out.push(format!("{} : {path}", t("file")));
        return out;
    }
    // node of a Grade section: compared to the one of the same section
    let same = |k: &NodeKind| match (k, &n.kind) {
        (NodeKind::ColorOp(a), NodeKind::ColorOp(b)) => a.op == b.op,
        (NodeKind::DigitalFilm(a), NodeKind::DigitalFilm(b)) => a.grain_only == b.grain_only,
        // one OCIO node, four catalogue entries: compared with the entry of its mode
        (NodeKind::Ocio(a), NodeKind::Ocio(b)) => a.mode == b.mode,
        // a HardShuffle is compared to the plain one (not to the catalogue's Copy)
        (NodeKind::HardShuffle(a), NodeKind::HardShuffle(_)) => **a == adam_engine::HardShuffleParams::default(),
        _ => std::mem::discriminant(k) == std::mem::discriminant(&n.kind),
    };
    let def = match &n.kind {
        NodeKind::Workflow(wp) => Some(NodeKind::Workflow(Box::new(crate::workflow_ui::at_defaults(wp)))),
        _ => node_catalog(engine).into_iter().map(|(_, k)| k).find(same),
    };
    if let Some(def) = &def {
        if let (Ok(a), Ok(b)) = (serde_json::to_value(&n.kind), serde_json::to_value(def)) {
            json_diff("", &a, &b, &mut out);
        }
    }
    // old nodes with numbered settings (old classic Grade, Blur, Merge…)
    let dp = n.kind.default_params();
    let names: &[&str] = match n.kind {
        NodeKind::Grade => &["blackpoint", "whitepoint", "lift", "gain", "multiply", "offset", "gamma", "mix", "invert mask"],
        NodeKind::Blur => &["size"],
        _ => &[],
    };
    for (k, (a, b)) in n.params.iter().zip(dp.iter()).enumerate() {
        if (a - b).abs() > 1e-6 && (k < names.len() || matches!(n.kind, NodeKind::Merge)) {
            let name = names.get(k).map(|s| s.to_string()).unwrap_or_else(|| format!("p{k}"));
            out.push(format!("{name} : {}", num(*a as f64)));
        }
    }
    out
}

fn num(v: f64) -> String {
    let s = format!("{v:.3}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() || s == "-" {
        "0".into()
    } else {
        s.to_string()
    }
}

fn short(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::Number(x) => num(x.as_f64().unwrap_or(0.0)),
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Bool(b) => if *b { t("on").to_string() } else { t("off").to_string() },
        serde_json::Value::Null => "—".into(),
        serde_json::Value::Array(a) if a.len() <= 4 && a.iter().all(|x| x.is_number()) => {
            format!("[{}]", a.iter().map(short).collect::<Vec<_>>().join(", "))
        }
        serde_json::Value::Array(a) => fill(t("{} item(s)"), &[&a.len()]),
        serde_json::Value::Object(_) => "…".into(),
    }
}

/// Leaf-by-leaf differences (long lists: their element count).
fn json_diff(prefix: &str, a: &serde_json::Value, b: &serde_json::Value, out: &mut Vec<String>) {
    use serde_json::Value;
    if a == b {
        return;
    }
    match (a, b) {
        (Value::Object(ma), Value::Object(mb)) => {
            for (k, va) in ma {
                let name = k.replace('_', " ");
                // the variant wrapper ("Bokeh", "Raw"…) is not part of the name
                let p = if prefix.is_empty() && ma.len() == 1 && k.chars().next().is_some_and(|c| c.is_uppercase()) {
                    String::new()
                } else if prefix.is_empty() {
                    name
                } else {
                    format!("{prefix} › {name}")
                };
                json_diff(&p, va, mb.get(k).unwrap_or(&Value::Null), out);
            }
        }
        _ => {
            let label = if prefix.is_empty() { t("settings").to_string() } else { prefix.to_string() };
            out.push(format!("{label} : {}", short(a)));
        }
    }
}

/// Alignment shortcuts (graph nodes, points in the viewer): by default Ctrl+Alt + C column,
/// R row, arrows edges; Ctrl+Alt+Shift + H / V distribute.
pub fn align_shortcut(i: &egui::InputState) -> Option<Align> {
    Align::ALL.iter().find(|(_, _, act)| keys::pressed(i, *act)).map(|(a, _, _)| *a)
}

/// Aligns / distributes points (image pixels, y down). Column / row: on point
/// `anchor` (the active point), otherwise on their mean.
pub fn align_points(pts: &mut [[f32; 2]], a: Align, anchor: Option<usize>) {
    if pts.len() < 2 {
        return;
    }
    let n = pts.len() as f32;
    let mean = [pts.iter().map(|p| p[0]).sum::<f32>() / n, pts.iter().map(|p| p[1]).sum::<f32>() / n];
    let refp = anchor.and_then(|k| pts.get(k).copied()).unwrap_or(mean);
    match a {
        Align::Column => pts.iter_mut().for_each(|p| p[0] = refp[0]),
        Align::Row => pts.iter_mut().for_each(|p| p[1] = refp[1]),
        Align::Left => {
            let x = pts.iter().map(|p| p[0]).fold(f32::MAX, f32::min);
            pts.iter_mut().for_each(|p| p[0] = x);
        }
        Align::Right => {
            let x = pts.iter().map(|p| p[0]).fold(f32::MIN, f32::max);
            pts.iter_mut().for_each(|p| p[0] = x);
        }
        Align::Top => {
            let y = pts.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
            pts.iter_mut().for_each(|p| p[1] = y);
        }
        Align::Bottom => {
            let y = pts.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
            pts.iter_mut().for_each(|p| p[1] = y);
        }
        Align::SpreadH | Align::SpreadV => {
            let c = if a == Align::SpreadH { 0 } else { 1 };
            let mut order: Vec<usize> = (0..pts.len()).collect();
            order.sort_by(|&p, &q| pts[p][c].partial_cmp(&pts[q][c]).unwrap_or(std::cmp::Ordering::Equal));
            let (lo, hi) = (pts[order[0]][c], pts[order[order.len() - 1]][c]);
            for (k, &i) in order.iter().enumerate() {
                pts[i][c] = lo + (hi - lo) * k as f32 / (order.len() - 1) as f32;
            }
        }
    }
}

/// Arrowhead at end `b` of a wire coming from `a`.
/// Title of a Dot's thumbnail: its label, otherwise what the nearest upstream Read or Shuffle
/// extracts (a Shuffle's layer, a Read's file), with "+ n" if n nodes
/// modify it in between (Dots don't count).
pub fn dot_title(engine: &Engine, id: usize) -> String {
    let Some(dot) = engine.graph.get(id) else { return String::new() };
    if !dot.label.trim().is_empty() {
        return dot.label.trim().to_string();
    }
    let mut cur = dot.inputs.first().copied().flatten();
    let mut between = 0;
    let mut first: Option<String> = None;
    for _ in 0..256 {
        let Some(c) = cur else { break };
        let Some(n) = engine.graph.get(c) else { break };
        let found = match &n.kind {
            NodeKind::Shuffle { layer } if !layer.is_empty() => Some(layer.clone()),
            NodeKind::Read { path, .. } => Some(std::path::Path::new(path).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| n.name.clone())),
            _ => None,
        };
        if let Some(f) = found {
            return if between > 0 { format!("{f} + {between}") } else { f };
        }
        if n.kind != NodeKind::Dot {
            first.get_or_insert_with(|| n.name.clone());
            between += 1;
        }
        cur = n.inputs.get(n.kind.passthrough_input()).copied().flatten();
    }
    first.unwrap_or_default()
}

/// On-screen length of the small wire of a Dot without input.
/// How far from an input's arrow or point (screen points, whatever the zoom) a press still
/// grabs it: no need to aim at the pixel.
const GRAB: f32 = 10.0;

/// Distance from `p` to the segment `a`–`b`.
fn seg_dist(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let d = b - a;
    let t = ((p - a).dot(d) / d.length_sq().max(1e-6)).clamp(0.0, 1.0);
    (a + d * t - p).length()
}

fn dot_stub(z: f32) -> f32 {
    (22.0 * z).max(12.0f32.min(40.0 * z))
}

fn wire_arrow(painter: &egui::Painter, a: Pos2, b: Pos2, z: f32, col: Color32) {
    let d = b - a;
    let len = d.length();
    if len < 8.0 {
        return;
    }
    let u = d / len;
    let n = Vec2::new(-u.y, u.x);
    let s = (7.0 * z).clamp(4.0f32.min(14.0 * z), 10.0);
    painter.add(egui::Shape::convex_polygon(vec![b, b - u * s + n * s * 0.5, b - u * s - n * s * 0.5], col, Stroke::NONE));
}

/// Connects `from` into input `slot` of `to`; when the graph refuses because of a loop, the
/// notice that says so, the graph unchanged.
fn connect_or_say(graph: &mut adam_engine::Graph, from: usize, to: usize, slot: usize) -> Option<String> {
    let looping = from == to || graph.depends_on(from, to);
    (!graph.connect(from, to, slot) && looping).then(|| t("That would make a loop: the wire stays where it was").to_string())
}

/// Input `slot` of node `to` disconnected; nothing when the node or that input is not there any
/// more (a drop after an undo, say).
fn disconnect(graph: &mut adam_engine::Graph, to: usize, slot: usize) {
    if let Some(i) = graph.get_mut(to).and_then(|n| n.inputs.get_mut(slot)) {
        *i = None;
    }
}

/// The wire from `src` into `from` (node, input) moved to `to`: false, and the wire left where it
/// was, when the new place is refused (a loop, an input the node does not have). The wire was
/// taken off first and lost.
fn move_wire_head(graph: &mut adam_engine::Graph, from: (usize, usize), src: usize, to: (usize, usize)) -> bool {
    let old = graph.get(from.0).and_then(|n| n.inputs.get(from.1).copied().flatten());
    if let Some(n) = graph.get_mut(from.0).filter(|n| from.1 < n.inputs.len()) {
        n.inputs[from.1] = None;
    }
    if graph.connect(src, to.0, to.1) {
        return true;
    }
    if let Some(n) = graph.get_mut(from.0).filter(|n| from.1 < n.inputs.len()) {
        n.inputs[from.1] = old;
    }
    false
}

#[cfg(test)]
mod creation_tests {
    use super::*;
    use adam_engine::{ColorOp, ColorOpParams};

    /// A wire's head dropped where it would make a loop stays where it was.
    #[test]
    fn a_refused_wire_move_keeps_the_wire() {
        let mut g = adam_engine::Graph::default();
        let read = g.add("Read1", NodeKind::read(0, "X:/a.exr"), vec![], [0.0, 0.0]);
        let a = g.add("A", NodeKind::ColorGrade(Box::default()), vec![Some(read), None], [0.0, 100.0]);
        let b = g.add("B", NodeKind::ColorGrade(Box::default()), vec![Some(a), None], [0.0, 200.0]);
        let c = g.add("C", NodeKind::ColorGrade(Box::default()), vec![Some(b), None], [0.0, 300.0]);
        // C's wire from B onto A's input: B already reads A, a loop
        assert!(!move_wire_head(&mut g, (c, 0), b, (a, 0)));
        assert_eq!(g.get(c).unwrap().inputs[0], Some(b), "the wire is kept");
        assert_eq!(g.get(a).unwrap().inputs[0], Some(read));
        // a move that is allowed goes through
        let d = g.add("D", NodeKind::ColorGrade(Box::default()), vec![None, None], [200.0, 300.0]);
        assert!(move_wire_head(&mut g, (c, 0), b, (d, 0)));
        assert_eq!((g.get(c).unwrap().inputs[0], g.get(d).unwrap().inputs[0]), (None, Some(b)));
    }

    /// A wire dropped where it would make a loop (its start onto a node below, a new wire onto
    /// an input above) is refused with the reason, the graph unchanged; one that is allowed
    /// connects. Taking a wire off an input the node no longer has does nothing.
    #[test]
    fn a_wire_drop_that_would_loop_is_said() {
        let mut g = adam_engine::Graph::default();
        let read = g.add("Read1", NodeKind::read(0, "X:/a.exr"), vec![], [0.0, 0.0]);
        let a = g.add("A", NodeKind::ColorGrade(Box::default()), vec![Some(read), None], [0.0, 100.0]);
        let b = g.add("B", NodeKind::ColorGrade(Box::default()), vec![Some(a), None], [0.0, 200.0]);
        assert_eq!(connect_or_say(&mut g, b, a, 0), Some(t("That would make a loop: the wire stays where it was").to_string()));
        assert_eq!(g.get(a).unwrap().inputs[0], Some(read));
        assert_eq!(connect_or_say(&mut g, a, a, 1), Some(t("That would make a loop: the wire stays where it was").to_string()));
        assert_eq!(connect_or_say(&mut g, read, b, 1), None);
        assert_eq!(g.get(b).unwrap().inputs[1], Some(read));
        disconnect(&mut g, b, 1);
        assert_eq!(g.get(b).unwrap().inputs[1], None);
        disconnect(&mut g, b, 40);
        disconnect(&mut g, 999, 0);
    }

    /// As in Gear Comp: a Read, a Grade created under the Read, then a Cryptomatte created with the
    /// Grade selected → the Cryptomatte reads the Grade's image and connects to its mask.
    #[test]
    fn crypto_branche_sur_le_mask_du_grade() {
        let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
        e.sources.push(adam_engine::Source::synthetic(256, 256));
        let rd = e.graph.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let mut g = GraphUi::new(None);
        let origin = Pos2::ZERO;
        g.selected = Some(rd);
        g.selection = [rd].into_iter().collect();
        g.create_node(&mut e, origin, NodeKind::ColorGrade(Box::default()), Pos2::new(100.0, 200.0), true);
        let grade = g.selected.unwrap();
        assert_eq!(e.graph.get(grade).unwrap().inputs[0], Some(rd), "Grade connected to the Read");
        g.create_node(
            &mut e,
            origin,
            NodeKind::Cryptomatte { layer: String::new(), selection: vec![], matte_only: false, preview: true, strokes: vec![], edge_colours: true },
            Pos2::new(300.0, 200.0),
            false,
        );
        let crypto = g.selected.unwrap();
        let cn = e.graph.get(crypto).unwrap();
        assert_eq!(cn.inputs[0], Some(rd), "Cryptomatte: reads the Grade's image (the Read)");
        assert!(!cn.hide_input, "Cryptomatte: input wire visible");
        let mask_slot = e.graph.get(grade).unwrap().kind.input_names().iter().position(|s| *s == "mask").unwrap();
        assert_eq!(e.graph.get(grade).unwrap().inputs[mask_slot], Some(crypto), "Grade: mask = the Cryptomatte");
    }

    /// Dot thumbnail title: the Shuffle's layer, the Read's file, "+ n" for the nodes
    /// in between, custom label takes priority.
    #[test]
    fn titre_des_vignettes_de_dot() {
        let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
        let rd = e.graph.add("Read1", NodeKind::read(0, "X:/a/Master_03.0001.exr"), vec![], [0.0, 0.0]);
        let sh = e.graph.add("Shuffle1", NodeKind::Shuffle { layer: "diffuse".into() }, vec![Some(rd)], [0.0, 100.0]);
        let d1 = e.graph.add("Dot1", NodeKind::Dot, vec![Some(sh)], [0.0, 200.0]);
        let gr = e.graph.add("Grade1", NodeKind::ColorGrade(Box::default()), vec![Some(d1), None], [0.0, 300.0]);
        let inv = e.graph.add("Invert1", NodeKind::Invert(Box::default()), vec![Some(gr), None], [0.0, 400.0]);
        let d2 = e.graph.add("Dot2", NodeKind::Dot, vec![Some(inv)], [0.0, 500.0]);
        let d3 = e.graph.add("Dot3", NodeKind::Dot, vec![Some(rd)], [200.0, 100.0]);
        let d4 = e.graph.add("Dot4", NodeKind::Dot, vec![Some(d2)], [0.0, 600.0]);
        assert_eq!(dot_title(&e, d1), "diffuse");
        assert_eq!(dot_title(&e, d2), "diffuse + 2");
        assert_eq!(dot_title(&e, d4), "diffuse + 2");
        assert_eq!(dot_title(&e, d3), "Master_03.0001");
        e.graph.get_mut(d2).unwrap().label = "car alone".into();
        assert_eq!(dot_title(&e, d2), "car alone");
    }

    /// Ctrl+F: the name, the label and the type match whatever the case, in graph order (top to
    /// bottom, then left to right); an empty text matches nothing.
    #[test]
    fn find_by_name_label_and_type() {
        let mut g = adam_engine::Graph::default();
        let rd = g.add("Read1", NodeKind::read(0, "X:/plate.exr"), vec![], [0.0, 0.0]);
        let gr = g.add("Grade1", NodeKind::ColorGrade(Box::default()), vec![Some(rd), None], [0.0, 100.0]);
        g.get_mut(gr).unwrap().label = "sky fix".into();
        let bl = g.add("Blur1", NodeKind::Blur, vec![Some(gr), None], [200.0, 100.0]);
        let ex = g.add(
            "Final",
            NodeKind::ColorOp(Box::new(ColorOpParams { op: ColorOp::Exposure, ..Default::default() })),
            vec![Some(bl), None],
            [0.0, 200.0],
        );
        assert_eq!(find_matches(&g, "grade"), vec![gr]);
        assert_eq!(find_matches(&g, "SKY"), vec![gr]);
        assert_eq!(find_matches(&g, " exposure "), vec![ex]);
        assert_eq!(find_matches(&g, "1"), vec![rd, gr, bl]);
        assert!(find_matches(&g, "").is_empty());
        assert!(find_matches(&g, "nothing like it").is_empty());
    }

    /// The graph badge's messages: a Read whose file is missing says so (`node_issues`, read by
    /// the badge, the Properties panel and node_details), a sound Read says nothing.
    #[test]
    fn read_missing_file_is_an_issue() {
        let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
        e.sources.push(adam_engine::Source::synthetic(256, 256));
        e.sources.push(adam_engine::Source::missing("X:/nowhere/plate.exr"));
        let ok = e.graph.add("Read1", NodeKind::read(0, "X:/plate.exr"), vec![], [0.0, 0.0]);
        let gone = e.graph.add("Read2", NodeKind::read(1, "X:/nowhere/plate.exr"), vec![], [200.0, 0.0]);
        e.set_frame(1);
        assert!(e.node_issues(ok).is_empty());
        let issues = e.node_issues(gone);
        assert_eq!(issues.len(), 1, "{issues:?}");
        assert_eq!(issues[0].severity, adam_engine::Severity::Error);
        assert_eq!(issues[0].text, "X:/nowhere/plate.exr: file missing");
        // the window's own findings join the list
        e.window_issues.insert(ok, vec![adam_engine::Issue::warning("output folder does not exist: X:/out (made when rendering)")]);
        assert_eq!(e.node_issues(ok).len(), 1);
    }

    /// Your case: a Ramp created (Tab) with a Dot selected is not inserted in the stream.
    #[test]
    fn masque_pur_jamais_insere_dans_le_flux() {
        let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
        e.sources.push(adam_engine::Source::synthetic(256, 256));
        let rd = e.graph.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let dot = e.graph.add("Dot1", NodeKind::Dot, vec![Some(rd)], [0.0, 100.0]);
        let after = e.graph.add("Dot2", NodeKind::Dot, vec![Some(dot)], [0.0, 200.0]);
        let mut g = GraphUi::new(None);
        g.selected = Some(dot);
        g.selection = [dot].into_iter().collect();
        let crypto =
            NodeKind::Cryptomatte { layer: String::new(), selection: vec![], matte_only: false, preview: true, strokes: vec![], edge_colours: true };
        g.create_node(&mut e, Pos2::ZERO, crypto, Pos2::new(100.0, 150.0), true);
        assert_eq!(e.graph.get(after).unwrap().inputs[0], Some(dot), "the downstream flow is untouched");
    }
}

/// Mask nodes (their "mask" point dropped on a node connects the mask to its mask).
fn is_mask_kind(k: &NodeKind) -> bool {
    matches!(k, NodeKind::Cryptomatte { .. } | NodeKind::Roto { .. } | NodeKind::Ramp(_) | NodeKind::Mask(_) | NodeKind::RampP(_) | NodeKind::DataMask(_))
}

/// Pure masks: their output only goes to a mask input, and they are never inserted in the
/// stream. Not the Ramp: it is also used as an image (two colors), e.g. on a Merge's A input.
fn pure_mask(k: &NodeKind) -> bool {
    is_mask_kind(k) && !matches!(k, NodeKind::Ramp(_))
}

/// Input `slot` is the A or B of a node merging two images (Merge, Layer Blend, Z Merge): a matte aimed
/// at it is merged there, not sent to the mask.
fn merges_a_or_b(k: &NodeKind, slot: usize) -> bool {
    matches!(k, NodeKind::Merge | NodeKind::LayerBlend(_) | NodeKind::AddMix(_) | NodeKind::ZMerge(_)) && matches!(k.input_names().get(slot), Some(&"A" | &"B"))
}

#[cfg(test)]
mod gesture_tests {
    use super::*;

    /// Scene: Read → Grade, Ramp on the right. The gesture is done with real mouse events.
    fn scene() -> Option<(Engine, usize, usize, usize)> {
        let (mut e, _, _) = adam_render::headless_engine(256).ok()?;
        e.sources.push(adam_engine::Source::synthetic(256, 256));
        let rd = e.graph.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let grade = e.graph.add("Grade1", NodeKind::ColorGrade(Box::default()), vec![Some(rd), None], [0.0, 150.0]);
        let ramp = e.graph.add("Ramp1", NodeKind::Ramp(Box::default()), vec![None, None], [300.0, 150.0]);
        Some((e, rd, grade, ramp))
    }

    /// Same scene with a Roto (pure mask) instead of the Ramp.
    fn scene_roto() -> Option<(Engine, usize, usize, usize)> {
        let (mut e, _, _) = adam_render::headless_engine(256).ok()?;
        e.sources.push(adam_engine::Source::synthetic(256, 256));
        let rd = e.graph.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let grade = e.graph.add("Grade1", NodeKind::ColorGrade(Box::default()), vec![Some(rd), None], [0.0, 150.0]);
        let roto = e.graph.add("Roto1", NodeKind::Roto { shapes: vec![], invert: false }, vec![None, None], [300.0, 150.0]);
        Some((e, rd, grade, roto))
    }

    /// Drags from `a` to `b` (left button) in the graph; returns the graph origin.
    fn drag(e: &mut Engine, g: &mut GraphUi, a: impl Fn(&GraphUi, &Engine, Pos2) -> Pos2, b: impl Fn(&GraphUi, &Engine, Pos2) -> Pos2) {
        let ctx = egui::Context::default();
        crate::theme::apply(&ctx);
        let thumbs = crate::thumbs::Thumbs::new(false);
        let frame = |e: &mut Engine, g: &mut GraphUi, ev: Vec<egui::Event>| -> Pos2 {
            let raw = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 800.0))), events: ev, ..Default::default() };
            let mut origin = Pos2::ZERO;
            let _ = crate::test_frame(&ctx, raw, |ui| {
                origin = ui.available_rect_before_wrap().min;
                g.show(ui, e, &thumbs);
            });
            origin
        };
        frame(e, g, vec![]);
        let origin = frame(e, g, vec![]);
        let (pa, pb) = (a(g, e, origin), b(g, e, origin));
        let press = |p: Pos2, down: bool| egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: down, modifiers: Default::default() };
        frame(e, g, vec![egui::Event::PointerMoved(pa)]);
        frame(e, g, vec![press(pa, true)]);
        for k in 1..=10 {
            let p = pa + (pb - pa) * (k as f32 / 10.0);
            frame(e, g, vec![egui::Event::PointerMoved(p)]);
        }
        frame(e, g, vec![press(pb, false)]);
        frame(e, g, vec![]);
    }

    fn node_rect(g: &GraphUi, e: &Engine, id: usize, origin: Pos2) -> Rect {
        g.rect_for(origin, e.graph.get(id).unwrap())
    }

    /// A connected node, moved alone onto another wire: it leaves its place (its neighbors
    /// rejoin) and is inserted on that wire.
    #[test]
    fn noeud_branche_lache_sur_un_cable_s_y_insere() {
        let Some((mut e, rd, grade, _)) = scene() else { return };
        let below = e.graph.add("Dot1", NodeKind::Dot, vec![Some(grade)], [NODE_W * 0.5, 320.0]);
        let rd2 = e.graph.add("Read2", NodeKind::read(0, String::new()), vec![], [600.0, 0.0]);
        let dot2 = e.graph.add("Dot2", NodeKind::Dot, vec![Some(rd2)], [600.0 + NODE_W * 0.5, 450.0]);
        let mut g = GraphUi::new(None);
        drag(
            &mut e,
            &mut g,
            |g, e, o| node_rect(g, e, grade, o).center(),
            |g, e, o| {
                let a = GraphUi::output_pos(node_rect(g, e, rd2, o));
                let b = node_rect(g, e, dot2, o).center();
                a + (b - a) * 0.5
            },
        );
        assert_eq!(e.graph.get(below).unwrap().inputs[0], Some(rd), "the old flow joins up again");
        assert_eq!(e.graph.get(grade).unwrap().inputs[0], Some(rd2), "Grade connected to Read2");
        assert_eq!(e.graph.get(dot2).unwrap().inputs[0], Some(grade), "Grade inserted before Dot2");
    }

    /// Read → Cryptomatte, and a free Roto on the right: the clean base (the crypto) goes to the mask
    /// of the Roto, which adds to it (the user's gesture).
    fn scene_crypto_roto() -> Option<(Engine, usize, usize)> {
        let (mut e, _, _) = adam_render::headless_engine(256).ok()?;
        e.sources.push(adam_engine::Source::synthetic(256, 256));
        let rd = e.graph.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let cr = e.graph.add(
            "Cryptomatte1",
            NodeKind::Cryptomatte { layer: String::new(), selection: vec![], matte_only: false, preview: true, strokes: vec![], edge_colours: true },
            vec![Some(rd), None],
            [0.0, 150.0],
        );
        let ro = e.graph.add("Roto1", NodeKind::Roto { shapes: vec![], invert: false }, vec![None, None], [350.0, 300.0]);
        Some((e, cr, ro))
    }

    #[test]
    fn sortie_du_crypto_lachee_sur_le_roto_va_sur_son_entree() {
        let Some((mut e, cr, ro)) = scene_crypto_roto() else { return };
        let mut g = GraphUi::new(None);
        // dropped toward the top of the Roto: its main input (the base)
        drag(&mut e, &mut g, |g, e, o| GraphUi::output_pos(node_rect(g, e, cr, o)), |g, e, o| node_rect(g, e, ro, o).center_top() + Vec2::new(0.0, 3.0));
        assert_eq!(e.graph.get(ro).unwrap().inputs[0], Some(cr), "crypto as the Roto's base");
    }

    #[test]
    fn point_mask_du_roto_lache_sur_le_crypto() {
        let Some((mut e, cr, ro)) = scene_crypto_roto() else { return };
        let mut g = GraphUi::new(None);
        drag(
            &mut e,
            &mut g,
            |g, e, o| {
                let n = e.graph.get(ro).unwrap();
                GraphUi::input_pos(&n.kind, node_rect(g, e, ro, o), 1, n.inputs.len(), g.zoom)
            },
            |g, e, o| node_rect(g, e, cr, o).center(),
        );
        assert_eq!(e.graph.get(ro).unwrap().inputs[1], Some(cr), "crypto on the Roto's mask");
    }

    #[test]
    fn entree_du_roto_lachee_sur_le_crypto() {
        let Some((mut e, cr, ro)) = scene_crypto_roto() else { return };
        let mut g = GraphUi::new(None);
        drag(
            &mut e,
            &mut g,
            |g, e, o| {
                let n = e.graph.get(ro).unwrap();
                GraphUi::input_pos(&n.kind, node_rect(g, e, ro, o), 0, n.inputs.len(), g.zoom)
            },
            |g, e, o| node_rect(g, e, cr, o).center(),
        );
        assert_eq!(e.graph.get(ro).unwrap().inputs[0], Some(cr), "crypto as the Roto's base");
    }

    /// Wire dragged to the right edge: the graph scrolls to the right.
    #[test]
    fn cable_tire_au_bord_fait_defiler() {
        // control: same gesture, dropped in the middle (the graph frames itself at the start)
        let pan_with = |to: Vec2| {
            let (mut e, rd, _, _) = scene()?;
            let mut g = GraphUi::new(None);
            drag(&mut e, &mut g, |g, e, o| GraphUi::output_pos(node_rect(g, e, rd, o)), move |_, _, o| o + to);
            Some(g.pan)
        };
        let (Some(mid), Some(edge)) = (pan_with(Vec2::new(600.0, 300.0)), pan_with(Vec2::new(1195.0, 300.0))) else { return };
        assert!(edge.x < mid.x - 5.0, "the graph scrolled: reference {mid:?}, at the edge {edge:?}");
        assert!((edge.y - mid.y).abs() < 1.0, "no vertical scrolling");
    }

    /// Dot without input: its small wire above, dragged to a node, connects to it.
    #[test]
    fn petit_cable_d_un_dot_libre_se_branche() {
        let Some((mut e, rd, _, _)) = scene() else { return };
        let dot = e.graph.add("Dot1", NodeKind::Dot, vec![None], [600.0, 400.0]);
        let mut g = GraphUi::new(None);
        drag(
            &mut e,
            &mut g,
            |g, e, o| node_rect(g, e, dot, o).center_top() - Vec2::new(0.0, dot_stub(g.zoom) * 0.7),
            |g, e, o| node_rect(g, e, rd, o).center(),
        );
        assert_eq!(e.graph.get(dot).unwrap().inputs[0], Some(rd));
    }

    #[test]
    fn sortie_d_un_masque_pur_lachee_sur_le_grade_va_au_mask() {
        let Some((mut e, rd, grade, ramp)) = scene_roto() else { return };
        let mut g = GraphUi::new(None);
        drag(&mut e, &mut g, |g, e, o| GraphUi::output_pos(node_rect(g, e, ramp, o)), |g, e, o| node_rect(g, e, grade, o).center());
        let n = e.graph.get(grade).unwrap();
        assert_eq!(n.inputs[0], Some(rd), "the Grade's main input untouched");
        assert_eq!(n.inputs[1], Some(ramp), "Ramp on the Grade's mask");
    }

    /// The user's gesture: from the Ramp's "mask" point, dropped on the Grade.
    #[test]
    fn point_mask_du_ramp_lache_sur_le_grade_va_au_mask() {
        let Some((mut e, rd, grade, ramp)) = scene() else { return };
        let mut g = GraphUi::new(None);
        drag(
            &mut e,
            &mut g,
            |g, e, o| {
                let r = node_rect(g, e, ramp, o);
                let n = e.graph.get(ramp).unwrap();
                GraphUi::input_pos(&n.kind, r, 1, n.inputs.len(), g.zoom)
            },
            |g, e, o| node_rect(g, e, grade, o).center(),
        );
        let n = e.graph.get(grade).unwrap();
        assert_eq!(n.inputs[0], Some(rd), "the Grade's main input untouched");
        assert_eq!(n.inputs[1], Some(ramp), "Ramp on the Grade's mask");
        assert_eq!(e.graph.get(ramp).unwrap().inputs[1], None, "the Grade is not connected into the Ramp");
    }

    #[test]
    fn entree_du_grade_tiree_sur_un_masque_pur_va_au_mask() {
        let Some((mut e, rd, grade, ramp)) = scene_roto() else { return };
        let mut g = GraphUi::new(None);
        drag(
            &mut e,
            &mut g,
            |g, e, o| {
                let r = node_rect(g, e, grade, o);
                let n = e.graph.get(grade).unwrap();
                GraphUi::input_pos(&n.kind, r, 0, n.inputs.len(), g.zoom)
            },
            |g, e, o| GraphUi::output_pos(node_rect(g, e, ramp, o)),
        );
        let n = e.graph.get(grade).unwrap();
        assert_eq!(n.inputs[0], Some(rd), "the Grade's main input untouched");
        assert_eq!(n.inputs[1], Some(ramp), "Ramp on the Grade's mask");
    }

    /// Read → two Cryptomattes, a free Merge below them (#80: two mattes merged into one alpha).
    fn scene_two_mattes() -> Option<(Engine, usize, usize, usize)> {
        let (mut e, _, _) = adam_render::headless_engine(256).ok()?;
        e.sources.push(adam_engine::Source::synthetic(256, 256));
        let crypto = || NodeKind::Cryptomatte {
            layer: String::new(),
            selection: vec![],
            matte_only: false,
            preview: true,
            strokes: vec![],
            edge_colours: true,
        };
        let rd = e.graph.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let c1 = e.graph.add("Cryptomatte1", crypto(), vec![Some(rd), None], [-250.0, 150.0]);
        let c2 = e.graph.add("Cryptomatte2", crypto(), vec![Some(rd), None], [250.0, 150.0]);
        let m = e.graph.add("Merge1", NodeKind::Merge, vec![None, None, None], [0.0, 400.0]);
        Some((e, c1, c2, m))
    }

    fn input_point(g: &GraphUi, e: &Engine, id: usize, slot: usize, o: Pos2) -> Pos2 {
        let n = e.graph.get(id).unwrap();
        GraphUi::input_pos(&n.kind, node_rect(g, e, id, o), slot, n.inputs.len(), g.zoom)
    }

    /// Two mattes dropped on a Merge's A and B points stay there: the second used to take the
    /// mask input from the first, so the two could never be merged.
    #[test]
    fn two_mattes_dropped_on_a_merges_a_and_b_stay_there() {
        let Some((mut e, c1, c2, m)) = scene_two_mattes() else { return };
        let mut g = GraphUi::new(None);
        drag(&mut e, &mut g, |g, e, o| GraphUi::output_pos(node_rect(g, e, c1, o)), |g, e, o| input_point(g, e, m, 0, o));
        drag(&mut e, &mut g, |g, e, o| GraphUi::output_pos(node_rect(g, e, c2, o)), |g, e, o| input_point(g, e, m, 1, o));
        assert_eq!(e.graph.get(m).unwrap().inputs, vec![Some(c1), Some(c2), None], "A, B, mask");
    }

    /// From the Merge's A point onto a matte: the matte feeds A (the input grabbed).
    #[test]
    fn a_merges_a_drawn_onto_a_matte_takes_it() {
        let Some((mut e, c1, _, m)) = scene_two_mattes() else { return };
        let mut g = GraphUi::new(None);
        drag(&mut e, &mut g, |g, e, o| input_point(g, e, m, 0, o), |g, e, o| node_rect(g, e, c1, o).center());
        assert_eq!(e.graph.get(m).unwrap().inputs, vec![Some(c1), None, None], "A, B, mask");
    }

    /// A matte dropped on the Merge's body (not on a point) still masks it.
    #[test]
    fn a_matte_dropped_on_a_merges_body_goes_to_its_mask() {
        let Some((mut e, c1, _, m)) = scene_two_mattes() else { return };
        let mut g = GraphUi::new(None);
        drag(&mut e, &mut g, |g, e, o| GraphUi::output_pos(node_rect(g, e, c1, o)), |g, e, o| node_rect(g, e, m, o).center());
        assert_eq!(e.graph.get(m).unwrap().inputs[2], Some(c1), "on the mask");
    }
}

#[cfg(test)]
mod port_tests {
    use super::*;

    /// A camera, a light and an axis are drawn in the middle of the box another node fills: a
    /// column of nodes stays straight, aligning one moves it as it moves the others, and its wires
    /// leave and arrive on its outline. The 3D nodes that carry a picture stay boxes.
    #[test]
    fn shapes_keep_the_place_of_a_box() {
        let Ok((mut e, _, _)) = adam_render::headless_engine(64) else { return };
        let mut g = GraphUi::new(None);
        let origin = Pos2::new(40.0, 30.0);
        for (k, kind) in [NodeKind::Camera(Default::default()), NodeKind::Light(Default::default()), NodeKind::Axis(Default::default())].into_iter().enumerate() {
            assert!(kind_geo(&kind).is_some(), "{}", kind.label());
            let y = 200.0 * k as f32;
            let boxed = e.graph.add(&format!("Grade{k}"), NodeKind::Grade, vec![None, None], [300.0, y]);
            let id = e.graph.add(&format!("Shape{k}"), kind.clone(), vec![None], [20.0, y]);
            e.graph.get_mut(id).unwrap().thumb = true;
            for z in [0.2, 1.0, 2.0] {
                g.zoom = z;
                let (n, b) = (e.graph.get(id).unwrap(), e.graph.get(boxed).unwrap());
                let (r, rb) = (g.rect_for(origin, n), g.rect_for(origin, b));
                assert!((r.center().y - rb.center().y).abs() < 0.01 && (r.center().x - rb.center().x + 280.0 * z).abs() < 0.01, "{} at {z}", kind.label());
                // (at most 6 past a box on each side, a fifth of the 30 to the next row at the closest;
                // zoomed out, half of it, so that two in a column never touch)
                let most = if z < 0.35 { NODE_H + 30.0 } else { NODE_H + 12.0 };
                assert!(r.width() < rb.width() && r.height() <= most * z + 0.01, "{} at {z}: {r:?}", kind.label());
                let (i, o) = (GraphUi::input_pos(&kind, r, 0, 1, z), GraphUi::output_of(&kind, r));
                assert!((i.x - r.center().x).abs() < 0.01 && (o.x - i.x).abs() < 0.01, "above and under its middle");
                assert!(r.expand(0.01).contains(i) && r.expand(0.01).contains(o) && i.y < r.center().y && o.y > r.center().y, "{i:?} {o:?} in {r:?}");
                // (a wire to the side of it stops at it, short of the box's edge)
                let (from, _) = GraphUi::wire_ends(r, &kind, rb, &NodeKind::Grade);
                assert!(from.x > r.center().x && from.x <= r.max.x + 0.01, "{from:?}");
            }
            // put in the box's column: under it, as another box would be
            g.selection = [id, boxed].into_iter().collect();
            g.selected = Some(boxed);
            g.align_nodes(&mut e, Align::Column);
            let p = e.graph.get(id).unwrap().pos;
            assert!((p[0] - 300.0).abs() < 0.01 && (p[1] - y).abs() < 0.01, "{}: {p:?}", kind.label());
        }
        for kind in [NodeKind::Scene, NodeKind::Card(Default::default()), NodeKind::Render3D(Default::default()), NodeKind::Relight(Default::default()), NodeKind::Grade, NodeKind::Dot] {
            assert!(kind_geo(&kind).is_none(), "{}", kind.label());
        }
    }

    /// No two inputs of a node share a place (Render3D's bg and scene used to overlap).
    #[test]
    fn inputs_never_overlap() {
        let r = Rect::from_min_size(Pos2::ZERO, Vec2::new(NODE_W, NODE_H));
        let kinds = [
            NodeKind::Render3D(Default::default()),
            NodeKind::VectorBlur(Default::default()),
            NodeKind::STMap(Default::default()),
            NodeKind::Merge,
            NodeKind::ZMerge(Default::default()),
            NodeKind::Scene,
            NodeKind::GridWarp(Default::default()),
            NodeKind::ChromaKeyer(Default::default()),
            NodeKind::Caustics(Default::default()),
            NodeKind::LobeLight,
            NodeKind::Switch(Default::default()),
            NodeKind::Dissolve(Default::default()),
        ];
        for k in kinds {
            let n = k.input_names().len();
            let pts: Vec<Pos2> = (0..n).map(|i| GraphUi::input_pos(&k, r, i, n, 1.0)).collect();
            for a in 0..n {
                for b in a + 1..n {
                    assert!(pts[a].distance(pts[b]) > 8.0, "{}: inputs {a} and {b} overlap", k.label());
                }
            }
        }
    }
}

#[cfg(test)]
mod utility_agent_tests {
    use super::*;
    use serde_json::json;

    /// The assistant creates the utility nodes by their catalogue names, changes and animates
    /// their settings; "Copy" is a HardShuffle taking A's alpha.
    #[test]
    fn agent_creates_and_sets_utility_nodes() {
        let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
        e.sources.push(adam_engine::Source::synthetic(256, 256));
        let rd = e.graph.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let cat = agent_catalog(&e);
        let call = |e: &mut Engine, name: &str, a: serde_json::Value| adam_engine::agent::call(e, &cat, name, &a).unwrap_or_else(|err| panic!("{name}: {err}"));
        let types = call(&mut e, "node_types", json!({}));
        for ty in ["Premult", "Unpremult", "Switch", "Dissolve", "FrameHold", "FrameRange", "Keyer", "Sharpen", "Median", "TemporalSmooth", "Copy"] {
            assert!(types.as_array().unwrap().iter().any(|v| v == ty), "{ty} missing from node_types");
        }
        let changes: [(&str, &str, serde_json::Value); 10] = [
            ("Median", "/kind/Median/size", json!(2.0)),
            ("TemporalSmooth", "/kind/TemporalSmooth/radius", json!(5)),
            ("Premult", "/kind/Premult/all_layers", json!(true)),
            ("Unpremult", "/kind/Unpremult/invert", json!(true)),
            ("Switch", "/kind/Switch/which", json!(1.0)),
            ("Dissolve", "/kind/Dissolve/which", json!(0.5)),
            ("FrameHold", "/kind/FrameHold/frame", json!(12.0)),
            ("FrameRange", "/kind/FrameRange/last", json!(50)),
            ("Keyer", "/kind/Keyer/operation", json!(5)),
            ("Sharpen", "/kind/Sharpen/amount", json!(2.0)),
        ];
        for (ty, path, v) in changes {
            let id = call(&mut e, "insert_node", json!({"after": rd, "type": ty, "changes": [{"path": path, "value": v}]}))["id"].as_u64().unwrap() as usize;
            let d = call(&mut e, "node_details", json!({"id": id}));
            assert_eq!(d["type"], ty);
            assert_eq!(d["value"].pointer(path), Some(&v), "{ty} {path}");
            assert_eq!(e.graph.get(id).unwrap().inputs[0], Some(rd));
        }
        // an animated choice of input
        let sw = call(&mut e, "create_node", json!({"type": "Switch", "inputs": [rd]}))["id"].as_u64().unwrap() as usize;
        call(&mut e, "set_key", json!({"id": sw, "path": "/kind/Switch/which", "frame": 1, "value": 0}));
        call(&mut e, "set_key", json!({"id": sw, "path": "/kind/Switch/which", "frame": 11, "value": 4}));
        e.set_frame(6);
        let NodeKind::Switch(sp) = &e.graph.get(sw).unwrap().kind else { panic!() };
        assert_eq!(sp.input(), 2);
        // "Copy": a HardShuffle taking rgb from B and the alpha from A
        let cp = call(&mut e, "create_node", json!({"type": "Copy"}))["id"].as_u64().unwrap() as usize;
        let NodeKind::HardShuffle(hp) = &e.graph.get(cp).unwrap().kind else { panic!("Copy is a HardShuffle") };
        assert_eq!((hp.in1_src, hp.in2.as_str(), hp.in2_src, hp.map1), (0, "rgba", 1, [0, 1, 2, 7]));
    }

    /// The assistant creates a Scatter Points node by its catalogue name; node_details gives its
    /// settings' paths, which set_params changes (and its "axis" input).
    #[test]
    fn agent_creates_and_sets_scatter_points() {
        let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
        let cat = agent_catalog(&e);
        let call = |e: &mut Engine, name: &str, a: serde_json::Value| adam_engine::agent::call(e, &cat, name, &a).unwrap_or_else(|err| panic!("{name}: {err}"));
        let types = call(&mut e, "node_types", json!({}));
        assert!(types.as_array().unwrap().iter().any(|v| v == "Scatter Points"), "Scatter Points missing from node_types");
        let id = call(&mut e, "create_node", json!({"type": "Scatter Points"}))["id"].as_u64().unwrap() as usize;
        let d = call(&mut e, "node_details", json!({"id": id}));
        assert_eq!(d["value"].pointer("/kind/ScatterPoints/count"), Some(&json!(2000)));
        assert_eq!(d["value"].pointer("/kind/ScatterPoints/point_size"), Some(&json!(0.02f32 as f64)));
        assert_eq!(d["value"].pointer("/kind/ScatterPoints/shape"), Some(&json!("disc")));
        assert_eq!(d["value"].pointer("/kind/ScatterPoints/size/1"), Some(&json!(10.0)));
        let changes = json!([
            {"path": "/kind/ScatterPoints/count", "value": 50},
            {"path": "/kind/ScatterPoints/seed", "value": 9},
            {"path": "/kind/ScatterPoints/velocity/0", "value": 0.25},
            {"path": "/kind/ScatterPoints/colour", "value": [1.0, 0.5, 0.25]},
            {"path": "/kind/ScatterPoints/shape", "value": "square"},
        ]);
        call(&mut e, "set_params", json!({"id": id, "changes": changes}));
        let NodeKind::ScatterPoints(sp) = &e.graph.get(id).unwrap().kind else { panic!("a Scatter Points node") };
        assert_eq!((sp.count, sp.seed, sp.velocity[0], sp.colour, sp.shape.as_str()), (50, 9, 0.25, [1.0, 0.5, 0.25], "square"));
        assert_eq!(e.graph.get(id).unwrap().inputs.len(), 1);
        // animated like any number
        call(&mut e, "set_key", json!({"id": id, "path": "/kind/ScatterPoints/opacity", "frame": 1, "value": 0.0}));
        call(&mut e, "set_key", json!({"id": id, "path": "/kind/ScatterPoints/opacity", "frame": 11, "value": 1.0}));
        e.set_frame(11);
        let NodeKind::ScatterPoints(sp) = &e.graph.get(id).unwrap().kind else { panic!() };
        assert_eq!(sp.opacity, 1.0);
    }
}

/// A node dropped on the wire from `src` into `to` (node, input): it leaves its place (the main
/// stream rejoins, whatever else it fed is disconnected; its other inputs, a mask…, stay) and goes
/// on the wire by its main input. False, and the graph as it was, when that makes a loop
/// (`insert_on_wire`): tried on a copy first. The node was taken out of its place before the
/// check, so a refused drop still changed the comp, with nothing said.
#[cfg(test)]
fn move_onto_wire(graph: &mut adam_engine::Graph, node: usize, src: usize, to: (usize, usize)) -> bool {
    move_onto_wire_at(graph, node, None, src, to)
}

/// [`move_onto_wire`] with the wire taken on the node's input `input` (None: its main one, chosen
/// otherwise by right clicks during the drag); the neighbours left behind rejoin through its main
/// input either way.
fn move_onto_wire_at(graph: &mut adam_engine::Graph, node: usize, input: Option<usize>, src: usize, to: (usize, usize)) -> bool {
    let Some(main) = graph.get(node).map(|n| n.kind.main_input()) else { return false };
    let k = input.unwrap_or(main);
    let mut trial = graph.clone();
    let up = trial.get(node).and_then(|n| n.inputs.get(main).copied().flatten());
    for o in trial.ids().collect::<Vec<_>>() {
        if let Some(on) = trial.get_mut(o) {
            let main = on.kind.main_input();
            for (j, inp) in on.inputs.iter_mut().enumerate() {
                if *inp == Some(node) {
                    *inp = if j == main { up } else { None };
                }
            }
        }
    }
    if !insert_on_wire(&mut trial, node, k, src, to) {
        return false;
    }
    *graph = trial;
    true
}

/// `node` put on the wire from `src` into `to` (node, input), `src` into its input `k`; false,
/// and the wire left as it was, when that makes a loop: through the source (it reads the node)
/// or through the node's other inputs (one reads `to`). Only the first was checked: a Merge whose
/// A reads `to`, dropped on the wire, made a loop the graph is meant to refuse.
fn insert_on_wire(graph: &mut adam_engine::Graph, node: usize, k: usize, src: usize, to: (usize, usize)) -> bool {
    if graph.depends_on(src, node) || graph.get(node).is_none_or(|n| k >= n.kind.input_names().len()) {
        return false;
    }
    let before = graph.get(node).and_then(|n| n.inputs[k]);
    if let Some(n) = graph.get_mut(node) {
        n.inputs[k] = Some(src);
    }
    if graph.depends_on(node, to.0) {
        if let Some(n) = graph.get_mut(node) {
            n.inputs[k] = before;
        }
        return false;
    }
    if let Some(n) = graph.get_mut(to.0).filter(|n| to.1 < n.inputs.len()) {
        n.inputs[to.1] = Some(node);
    }
    true
}

#[cfg(test)]
mod text_agent_tests {
    use super::*;
    use serde_json::json;

    /// A node dropped on a wire is not put where one of its other inputs makes a loop.
    #[test]
    fn a_node_dropped_on_a_wire_makes_no_loop() {
        let mut g = adam_engine::Graph::default();
        let read = g.add("Read1", NodeKind::read(0, "X:/a.exr"), vec![], [0.0, 0.0]);
        let x = g.add("X", NodeKind::ColorGrade(Box::default()), vec![Some(read), None], [0.0, 100.0]);
        let y = g.add("Y", NodeKind::ColorGrade(Box::default()), vec![Some(x), None], [0.0, 200.0]);
        // F's mask reads Y, which reads X: F on the wire Read → X would loop
        let f = g.add("F", NodeKind::ColorGrade(Box::default()), vec![None, Some(y)], [200.0, 100.0]);
        assert!(!insert_on_wire(&mut g, f, 0, read, (x, 0)));
        assert_eq!((g.get(x).unwrap().inputs[0], g.get(f).unwrap().inputs[0]), (Some(read), None), "left as it was");
        assert!(!g.get(x).unwrap().inputs.iter().flatten().any(|&i| g.depends_on(i, x)), "no loop through X");
        // without that mask it goes on the wire
        g.get_mut(f).unwrap().inputs[1] = None;
        assert!(insert_on_wire(&mut g, f, 0, read, (x, 0)));
        assert_eq!((g.get(x).unwrap().inputs[0], g.get(f).unwrap().inputs[0]), (Some(f), Some(read)));
    }

    /// A node taken from its place and dropped on a wire where it would make a loop stays in its
    /// place: nothing it fed is rewired.
    #[test]
    fn a_refused_drop_on_a_wire_moves_nothing() {
        let mut g = adam_engine::Graph::default();
        let read = g.add("Read1", NodeKind::read(0, "X:/a.exr"), vec![], [0.0, 0.0]);
        let x = g.add("X", NodeKind::ColorGrade(Box::default()), vec![Some(read), None], [0.0, 100.0]);
        let y = g.add("Y", NodeKind::ColorGrade(Box::default()), vec![Some(x), None], [0.0, 200.0]);
        // F sits under Y and feeds Z; its mask reads Y. On the wire Read → X it would read what it feeds
        let f = g.add("F", NodeKind::ColorGrade(Box::default()), vec![Some(y), Some(y)], [0.0, 300.0]);
        let z = g.add("Z", NodeKind::ColorGrade(Box::default()), vec![Some(f), Some(f)], [0.0, 400.0]);
        let inputs = |g: &adam_engine::Graph| [x, y, f, z].map(|i| g.get(i).unwrap().inputs.clone());
        let before = inputs(&g);
        assert!(!move_onto_wire(&mut g, f, read, (x, 0)));
        assert_eq!(inputs(&g), before, "a refused drop changes no wire");
        // without the mask the drop goes through: Z's main stream rejoins Y, its mask is emptied
        g.get_mut(f).unwrap().inputs[1] = None;
        assert!(move_onto_wire(&mut g, f, read, (x, 0)));
        assert_eq!(g.get(x).unwrap().inputs[0], Some(f));
        assert_eq!(g.get(f).unwrap().inputs, vec![Some(read), None]);
        assert_eq!(g.get(z).unwrap().inputs, vec![Some(y), None]);
    }

    /// The assistant creates a Text node, writes its message and moves it, through the same
    /// JSON settings as every node; the burn-in is then evaluated with its tokens replaced.
    #[test]
    fn agent_creates_and_sets_text() {
        let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
        e.sources.push(adam_engine::Source::synthetic(256, 256));
        let rd = e.graph.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let cat = agent_catalog(&e);
        let call = |e: &mut Engine, name: &str, a: serde_json::Value| adam_engine::agent::call(e, &cat, name, &a).unwrap_or_else(|err| panic!("{name}: {err}"));
        let types = call(&mut e, "node_types", json!({}));
        assert!(types.as_array().unwrap().iter().any(|v| v == "Text"), "Text missing from node_types");
        let changes = json!([
            {"path": "/kind/Text/message", "value": "frame {frame:04}"},
            {"path": "/kind/Text/position", "value": [20.0, 200.0]},
            {"path": "/kind/Text/background", "value": true},
        ]);
        let id = call(&mut e, "insert_node", json!({"after": rd, "type": "Text", "changes": changes}))["id"].as_u64().unwrap() as usize;
        let d = call(&mut e, "node_details", json!({"id": id}));
        assert_eq!(d["type"], "Text");
        assert_eq!(d["value"].pointer("/kind/Text/message"), Some(&json!("frame {frame:04}")));
        assert_eq!(d["value"].pointer("/kind/Text/background"), Some(&json!(true)));
        assert_eq!(e.graph.get(id).unwrap().inputs[0], Some(rd));
        e.set_frame(7);
        assert_eq!(e.text_message(id).as_deref(), Some("frame 0007"));
    }
}
/// Is numpad key `k + 1` down? egui gives the same key for the main row and the numpad: Windows
/// tells them apart; elsewhere any digit counts.
fn numpad_down(k: usize) -> bool {
    #[cfg(windows)]
    {
        use windows::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_NUMPAD1};
        // SAFETY: plain query of the keyboard state, no pointer involved
        let s = unsafe { GetAsyncKeyState(VK_NUMPAD1.0 as i32 + k as i32) };
        s as u16 & 0x8000 != 0
    }
    #[cfg(not(windows))]
    {
        let _ = k;
        true
    }
}

/// The input of `to` that a Y connection takes: a free one (main first), else the main one when
/// `replace`; none on a node without inputs.
fn free_input(g: &adam_engine::Graph, to: usize, replace: bool) -> Option<usize> {
    let n = g.get(to)?;
    // (the inputs listed: not a group's hidden one)
    let listed = n.kind.input_names().len().min(n.inputs.len());
    if listed == 0 {
        return None;
    }
    // (the main input may be past the end: a Kernel without image input)
    let main = n.kind.main_input();
    std::iter::once(main).chain(0..listed).find(|&k| k < listed && n.inputs.get(k).is_some_and(Option::is_none)).or((replace && main < listed).then_some(main))
}

/// The mouse cursor in the window's points, asked to the system (egui's pointer is not updated
/// while files are dragged in from Explorer); None elsewhere than on Windows.
fn os_cursor_pos(ctx: &egui::Context) -> Option<Pos2> {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::POINT;
        use windows::Win32::UI::WindowsAndMessaging::GetCursorPos;
        let mut p = POINT::default();
        // SAFETY: GetCursorPos only writes the POINT it is given
        unsafe { GetCursorPos(&mut p) }.ok()?;
        let (inner, ppp) = ctx.input(|i| (i.viewport().inner_rect, i.pixels_per_point));
        Some(Pos2::new(p.x as f32 / ppp, p.y as f32 / ppp) - inner?.min.to_vec2())
    }
    #[cfg(not(windows))]
    {
        let _ = ctx;
        None
    }
}

#[cfg(test)]
mod menu_place_tests {
    use super::*;

    /// A toolset (Roto above and beside the Grade it masks, then a Blur) and a gizmo (a Blur),
    /// as files; the folder is deleted at the end.
    struct Files(std::path::PathBuf, crate::toolsets::Library, crate::toolsets::Library);

    impl Files {
        fn new(tag: &str) -> Files {
            let root = std::env::temp_dir().join(format!("adam_menu_place_{tag}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            let mut g = adam_engine::Graph::default();
            let roto = g.add("Roto1", NodeKind::Roto { shapes: vec![], invert: false }, vec![None, None], [250.0, 60.0]);
            let grade = g.add("Grade1", NodeKind::ColorGrade(Box::default()), vec![None, Some(roto)], [10.0, 100.0]);
            let blur = g.add("Blur1", NodeKind::Blur, vec![Some(grade)], [60.0, 260.0]);
            let mut tools = crate::toolsets::Library::new(root.join("toolsets"), vec![]);
            tools.save("Zz look", &g.copy_nodes(&[roto, grade, blur]).unwrap(), true).unwrap();
            let group = g.collapse_to_group(&[blur]).unwrap();
            std::fs::create_dir_all(root.join("gizmos")).unwrap();
            g.save_group_file(group, &root.join("gizmos").join("Zz box.gcompgizmo")).unwrap();
            let gizmos = crate::toolsets::Library::gizmos(root.join("gizmos"), vec![]);
            Files(root, tools, gizmos)
        }

        fn toolset(&mut self) -> GraphCmd {
            GraphCmd::Toolset(self.1.find("Zz look").unwrap())
        }

        fn gizmo(&mut self) -> GraphCmd {
            GraphCmd::Group(crate::groups_ui::GroupCmd::Gizmo(self.2.find("Zz box").unwrap()))
        }
    }

    impl Drop for Files {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const MOUSE: Pos2 = Pos2::new(300.0, 200.0);

    /// Read → Near → Far (two Grades), the view far from them, the mouse over the graph (where the
    /// Node menu's entry can be when it is clicked), `sel` selected; then `act`. Returns the
    /// interface and the nodes made in the graph shown.
    fn run(e: &mut Engine, sel: Option<usize>, act: impl FnOnce(&mut GraphUi) -> Vec<egui::Event>) -> (GraphUi, Vec<usize>) {
        e.graph = adam_engine::Graph::default();
        let read = e.graph.add("Read1", NodeKind::read(0, String::new()), vec![], [40.0, 0.0]);
        let near = e.graph.add("Near", NodeKind::ColorGrade(Box::default()), vec![Some(read), None], [40.0, 110.0]);
        e.graph.add("Far", NodeKind::ColorGrade(Box::default()), vec![Some(near), None], [2000.0, 3000.0]);
        let ctx = egui::Context::default();
        crate::theme::apply(&ctx);
        let thumbs = crate::thumbs::Thumbs::new(false);
        let mut g = GraphUi::new(None);
        let frame = |e: &mut Engine, g: &mut GraphUi, events: Vec<egui::Event>| {
            let raw = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 800.0))), events, ..Default::default() };
            let _ = crate::test_frame(&ctx, raw, |ui| g.show(ui, e, &thumbs));
        };
        // (the first frames show the whole graph)
        for _ in 0..5 {
            frame(e, &mut g, vec![]);
        }
        g.zoom = 0.5;
        g.pan = Vec2::new(-4000.0, 2500.0);
        g.selected = sel;
        g.selection = sel.into_iter().collect();
        frame(e, &mut g, vec![egui::Event::PointerMoved(MOUSE)]);
        let before: Vec<usize> = e.graph.ids().collect();
        let events = act(&mut g);
        frame(e, &mut g, events);
        frame(e, &mut g, vec![]);
        let new = e.graph.ids().filter(|i| !before.contains(i) && g.in_view(e, *i)).collect();
        (g, new)
    }

    fn command(e: &mut Engine, sel: Option<usize>, cmd: GraphCmd) -> (GraphUi, Vec<usize>) {
        run(e, sel, |g| {
            g.cmd = Some(cmd);
            vec![]
        })
    }

    fn pos(e: &Engine, id: usize) -> [f32; 2] {
        e.graph.get(id).unwrap().pos
    }

    /// The new toolset's Roto, Grade and Blur; they are placed relative to each other as saved.
    fn parts(e: &Engine, new: &[usize]) -> [usize; 3] {
        let [r, g, b] = *new else { panic!("three nodes: {new:?}") };
        let ([rx, ry], [gx, gy], [bx, by]) = (pos(e, r), pos(e, g), pos(e, b));
        assert_eq!([rx - gx, ry - gy], [240.0, -40.0], "the Roto's place beside the Grade");
        assert_eq!([bx - gx, by - gy], [50.0, 160.0], "the Blur's place under the Grade");
        [r, g, b]
    }

    /// Nothing selected: a toolset and a gizmo from the Node menu are at the center of the view, as
    /// a node from it is, not under the mouse (it is on the menu's entry).
    #[test]
    fn from_the_menu_without_selection_at_the_center_of_the_view() {
        let Ok((mut e, _, _)) = adam_render::headless_engine(64) else { return };
        let mut files = Files::new("center");
        let (g, new) = command(&mut e, None, GraphCmd::Add("Blur"));
        let center = pos(&e, new[0]);
        let c = g.to_graph(g.last_rect.min, g.last_rect.center());
        assert_eq!(center, [c.x, c.y]);
        let (_, new) = command(&mut e, None, files.toolset());
        let [roto, grade, _] = parts(&e, &new);
        assert_eq!([pos(&e, grade)[0], pos(&e, roto)[1]], center, "the toolset's top-left corner");
        let (_, new) = command(&mut e, None, files.gizmo());
        assert_eq!(pos(&e, new[0]), center, "the gizmo");
    }

    /// A node selected: the toolset's entry (the Grade; the Roto above it is a mask) and the gizmo
    /// are where a node from the same menu goes, just under the selected one, wherever the view is;
    /// what that one feeds makes room.
    #[test]
    fn from_the_menu_under_the_selected_node() {
        let Ok((mut e, _, _)) = adam_render::headless_engine(64) else { return };
        let mut files = Files::new("under");
        let (read, near, far) = (0, 1, 2);
        let (_, new) = command(&mut e, Some(read), GraphCmd::Add("Blur"));
        let under = pos(&e, new[0]);
        assert_eq!(under, [40.0, NODE_H + 70.0]);
        assert_eq!(pos(&e, near), [40.0, under[1] + NODE_H + 70.0], "what the Read fed is under the new node");
        assert_eq!(e.graph.get(near).unwrap().inputs[0], Some(new[0]));

        let (_, new) = command(&mut e, Some(read), files.toolset());
        let [_, grade, blur] = parts(&e, &new);
        assert_eq!(pos(&e, grade), under, "the toolset's entry");
        assert_eq!(e.graph.get(grade).unwrap().inputs[0], Some(read), "wired to the selected node");
        assert_eq!(pos(&e, near), [40.0, pos(&e, blur)[1] + NODE_H + 70.0], "what the Read feeds is under the whole toolset");
        assert_eq!(e.graph.get(near).unwrap().inputs[0], Some(read), "and still reads it");
        assert_eq!(pos(&e, far), [2000.0, 3000.0], "the rest of the tree does not move");

        let (_, new) = command(&mut e, Some(read), files.gizmo());
        assert_eq!(pos(&e, new[0]), under, "the gizmo");
        assert_eq!(pos(&e, near), [40.0, under[1] + NODE_H + 70.0]);
    }

    /// The right-click and Tab list puts a toolset or a gizmo at the point it was opened at.
    #[test]
    fn from_the_node_list_at_its_point() {
        let Ok((mut e, _, _)) = adam_render::headless_engine(64) else { return };
        let files = Files::new("list");
        for (name, sel) in [("zz look", None), ("zz look", Some(0)), ("zz box", None), ("zz box", Some(0))] {
            let (g, new) = run(&mut e, sel, |g| {
                g.toolsets = crate::toolsets::Library::new(files.0.join("toolsets"), vec![]);
                g.gizmos = crate::toolsets::Library::gizmos(files.0.join("gizmos"), vec![]);
                g.search = Some((MOUSE, name.into(), 0, true));
                vec![egui::Event::Key { key: egui::Key::Enter, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() }]
            });
            let at = g.to_graph(g.last_rect.min, MOUSE);
            let corner = new.iter().map(|&i| pos(&e, i)).reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1])]);
            assert_eq!(corner, Some([at.x, at.y]), "{name}, selected {sel:?}");
        }
    }
}
