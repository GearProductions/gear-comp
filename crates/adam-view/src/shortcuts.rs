//! Keyboard shortcuts: one table of every action the keyboard triggers, each with its context,
//! its label and its default keys, and the user's own keys (Settings) over it. Every shortcut
//! check of the interface goes through `pressed(input, Act::…)`, so a key changed in the
//! Settings is the one that fires.
//!
//! Node creation shortcuts (also in the Settings) are kept apart, in `Prefs::node_keys`: a key,
//! with or without Ctrl / Shift / Alt, creates the node connected below the selection, like Tab.
//! They take part in the same clash check, as keys of the Node Graph.
//!
//! Saved text of a key: "G", "Shift+B", "Ctrl+Alt+Left", "Ctrl+Comma"… and the numeric keypad's
//! arrows "NumpadLeft", "Shift+NumpadRight" (Num Lock off: the keypad's 4 / 6 / 8 / 2).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::RwLock;

/// Where an action's key is read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Context {
    /// Wherever the mouse is, as long as no text is being typed.
    Global,
    /// Mouse over the node graph.
    NodeGraph,
    /// Mouse over the image in the viewer.
    Viewer,
    /// Mouse over the viewer in 3D view.
    View3d,
    /// Mouse over the viewer or the timeline.
    Timeline,
    /// Brush keys: they follow the selected paint node wherever the mouse is.
    Paint,
    /// Roto shapes and Ramp points, mouse over the viewer.
    Roto,
    /// A RotoPaint's retouching tools, mouse over the viewer.
    RotoPaint,
    /// Mouse over the curve editor.
    CurveEditor,
    /// Mouse over the Dope Sheet.
    DopeSheet,
    /// Anywhere but over the node graph (the graph reads the same key for its own action).
    OutsideGraph,
    /// Keyboard in the script editor's code.
    ScriptEditor,
    /// Mask tools: the selected Mask node's keys, mouse over the viewer (the other viewer keys
    /// that share a key with them, such as P pause, are read when no Mask node is selected).
    Mask,
    /// Mouse over the Properties panel.
    Properties,
}

impl Context {
    pub const ALL: [Context; 14] = [
        Context::Global,
        Context::OutsideGraph,
        Context::NodeGraph,
        Context::Viewer,
        Context::View3d,
        Context::Timeline,
        Context::Paint,
        Context::Roto,
        Context::RotoPaint,
        Context::Mask,
        Context::CurveEditor,
        Context::DopeSheet,
        Context::ScriptEditor,
        Context::Properties,
    ];

    /// English name (translated with `t`).
    pub fn name(self) -> &'static str {
        match self {
            Context::Global => "Everywhere",
            Context::NodeGraph => "Node Graph",
            Context::Viewer => "Viewer",
            Context::View3d => "3D view",
            Context::Timeline => "Timeline",
            Context::Paint => "Paint (selected paint node)",
            Context::Roto => "Roto and Ramp points",
            Context::RotoPaint => "RotoPaint tools (mouse over the viewer)",
            Context::CurveEditor => "Curve editor",
            Context::DopeSheet => "Dope Sheet",
            Context::OutsideGraph => "Outside the Node Graph",
            Context::ScriptEditor => "Script editor",
            Context::Mask => "Mask tools (selected Mask node)",
            Context::Properties => "Properties",
        }
    }

    /// Whether one key may fire in both contexts at once, so that they must not share it:
    /// the same context, Global with any other, and the contexts read over the same area (the
    /// brush keys follow the selected node anywhere, the timeline keys work over the viewer).
    /// Roto points, the Mask tools, the 3D view and the brush never act together, nor the Mask
    /// tools and the other viewer keys: the selected node decides.
    /// The RotoPaint tools (over the viewer, a RotoPaint selected) take their keys from the
    /// graph's and the other brushes' there: D, X and T act on its tools then, not on the node.
    pub fn meets(self, other: Context) -> bool {
        use Context::*;
        if self == other || self == Global || other == Global {
            return true;
        }
        // read everywhere the node graph is not
        if self == OutsideGraph || other == OutsideGraph {
            return self != NodeGraph && other != NodeGraph;
        }
        let pair = |a: Context, b: Context| (self == a && other == b) || (self == b && other == a);
        pair(Paint, NodeGraph) || pair(Paint, Viewer) || pair(Paint, Timeline) || pair(Paint, CurveEditor) || pair(Paint, DopeSheet) || pair(Timeline, Viewer) || pair(Timeline, View3d) || pair(Timeline, Roto) || pair(Timeline, Mask) || pair(Timeline, RotoPaint)
    }
}

/// Modifiers an action ignores when its key does not name them (bits).
pub const SHIFT: u8 = 1;
pub const CTRL: u8 = 2;
pub const ALT: u8 = 4;
pub const ANY: u8 = SHIFT | CTRL | ALT;
pub const EXACT: u8 = 0;

/// Every action a key triggers. The order is the table's (`ACTIONS[a as usize]`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Act {
    // Global
    NewScene,
    OpenScene,
    Save,
    SaveAs,
    SaveVersion,
    Import,
    Settings,
    Quit,
    Undo,
    Redo,
    Copy,
    Cut,
    Paste,
    RenderWrite,
    ShortcutList,
    FullScreen,
    Thumbnails,
    Recompose,
    LightMixer,
    Proxy,
    InPoint,
    OutPoint,
    ClearInOut,
    CloseScene,
    NextScene,
    PrevScene,
    NewSession,
    NextPanel,
    PrevPanel,
    PanelMenu,
    RunScriptFile,
    // Node Graph
    NodeList,
    FrameNodes,
    GraphOneToOne,
    FindNode,
    NodeColour,
    Backdrop,
    Note,
    InsertDot,
    SnapToGrid,
    SelectAll,
    DeleteNodes,
    ConnectSelection,
    TapOrCutY,
    HideInputWires,
    HideMaskWire,
    Thumbnail,
    Disable,
    DuplicateLinked,
    GroupSelection,
    OpenGroup,
    ExpandGroup,
    LiveGroup,
    Precomp,
    CopyAsClones,
    ForceClone,
    Declone,
    GizmoToGroup,
    CopyToGroup,
    ViewerInput1,
    ViewerInput2,
    ViewerInput3,
    ViewerInput4,
    ViewerInput5,
    ViewerInput6,
    ViewerInput7,
    ViewerInput8,
    ViewerInput9,
    AlignColumn,
    AlignRow,
    AlignLeft,
    AlignRight,
    AlignTop,
    AlignBottom,
    DistributeH,
    DistributeV,
    NodeAbove,
    NodeBelow,
    NodeAboveAdd,
    NodeBelowAdd,
    SelectConnected,
    NodeInfo,
    FileNames,
    CommandBox,
    AutoPlace,
    SplayLast,
    SplayFirst,
    SplayLastA,
    SplayFirstA,
    ConnectBackwardA,
    SwapAB,
    MoveUpBranch,
    MoveDownBranch,
    DuplicateBranch,
    BookmarkToggle,
    BookmarkList,
    SaveLocation1,
    SaveLocation2,
    SaveLocation3,
    SaveLocation4,
    GoToLocation1,
    GoToLocation2,
    GoToLocation3,
    GoToLocation4,
    // Node Graph and viewer
    ZoomInSet,
    ZoomOutSet,
    VersionUp,
    VersionDown,
    VersionLatest,
    NextCamera,
    PrevCamera,
    ReplaceInPaths,
    UdimImport,
    PasteValues,
    ExprLinks,
    // Viewer
    FitImage,
    ImageOneToOne,
    AlphaChannel,
    Compare,
    View3dToggle,
    Region,
    LightMixCompare,
    PrevView,
    NextView,
    BrushAdd,
    BrushOpacity,
    MaskWand,
    MaskPen,
    MaskRect,
    MaskShape,
    MatteRefine,
    DeleteAnnotation,
    ViewerFill,
    ZoomLock,
    MatteOverlay,
    ViewerBar,
    InfoBar,
    Overlays,
    SwapCompare,
    PrevB,
    NextB,
    ViewerSettings,
    InputProcess,
    PixelAspect,
    // 3D view
    Frame3d,
    Select3d,
    ViewTop,
    ViewBottom,
    ViewLeft,
    ViewRight,
    ViewFront,
    ViewBack,
    ViewPerspective,
    HandleTranslate,
    HandleRotate,
    HandleScale,
    SoftSelection,
    View3dSettings,
    LockCamera,
    // Timeline
    PlayPause,
    PlayBackward,
    Stop,
    PlayForward,
    PrevFrame,
    NextFrame,
    GoToIn,
    GoToOut,
    PrevKey,
    NextKey,
    PrevDoubt,
    NextDoubt,
    FirstDoubt,
    ClearIn,
    ClearOut,
    HalfwayIn,
    HalfwayOut,
    SkipBack,
    SkipOn,
    NudgeBack,
    NudgeOn,
    NudgeSkipBack,
    NudgeSkipOn,
    // Paint
    BrushToggle,
    BrushEraser,
    BrushSwap,
    BrushClone,
    BrushSmaller,
    BrushBigger,
    // Roto
    RotoBezier,
    RotoFinish,
    RotoTangents,
    RotoFeather,
    DeletePoints,
    RotoNextMode,
    RotoTransform,
    // RotoPaint
    PaintDodgeBurn,
    PaintBlurSharpen,
    PaintOnion,
    // Curve editor
    FrameCurves,
    DeleteKeys,
    CatmullRom,
    SelectAllKeys,
    CopyExpression,
    CopyLink,
    CopyCurve,
    // Outside the node graph
    OpenDopeSheet,
    // Script editor
    RunScript,
    // Several viewers, panels, flipbook (viewers.rs, panels.rs, flipbook.rs)
    NewViewer,
    FloatViewer,
    PauseViewer,
    UpdateViewer,
    BroadcastMonitor,
    NodeBuffer,
    Flipbook,
    CloseAllPanels,
    SelectOpenPanels,
    ClosePanel,
    ScriptPrevious,
    ScriptNext,
    IndentLines,
    DedentLines,
    CommentLines,
}

/// One action of the table.
pub struct Def {
    pub act: Act,
    /// Saved in the preferences: never changes once given.
    pub id: &'static str,
    /// Where the key is read: the first is the one the editor lists it under.
    pub ctx: &'static [Context],
    /// English label (translated with `t`).
    pub label: &'static str,
    /// Default keys (most actions have one).
    pub keys: &'static [&'static str],
    /// Modifiers ignored when the key does not name them (`SHIFT`, `CTRL`, `ALT` bits): those the
    /// action reads itself (Shift+[ softer, Shift+\ every node…) or that the key always accepted.
    pub loose: u8,
    /// Not rebindable: the system's clipboard keys, a key held while dragging, the digits.
    pub fixed: bool,
    /// Fires when the key is held, not tapped: it may share its key with a tapped action, whose
    /// tap still passes (at the key's release).
    pub held: bool,
}

const G: &[Context] = &[Context::Global];
const NG: &[Context] = &[Context::NodeGraph];
const NG_ROTO: &[Context] = &[Context::NodeGraph, Context::Roto];
const VW: &[Context] = &[Context::Viewer];
const NG_VW: &[Context] = &[Context::NodeGraph, Context::Viewer];
const V3: &[Context] = &[Context::View3d];
const TL: &[Context] = &[Context::Timeline];
const PT: &[Context] = &[Context::Paint];
const RT: &[Context] = &[Context::Roto];
const RP: &[Context] = &[Context::RotoPaint];
const CE: &[Context] = &[Context::CurveEditor];
const CE_DS: &[Context] = &[Context::CurveEditor, Context::DopeSheet];
const OG: &[Context] = &[Context::OutsideGraph];
const SE: &[Context] = &[Context::ScriptEditor];
const MK: &[Context] = &[Context::Mask];
const PR: &[Context] = &[Context::Properties];

const fn d(act: Act, id: &'static str, ctx: &'static [Context], label: &'static str, keys: &'static [&'static str], loose: u8) -> Def {
    Def { act, id, ctx, label, keys, loose, fixed: false, held: false }
}

const fn fixed(act: Act, id: &'static str, ctx: &'static [Context], label: &'static str, keys: &'static [&'static str], loose: u8) -> Def {
    Def { act, id, ctx, label, keys, loose, fixed: true, held: false }
}

const fn on_hold(act: Act, id: &'static str, ctx: &'static [Context], label: &'static str, keys: &'static [&'static str]) -> Def {
    Def { act, id, ctx, label, keys, loose: EXACT, fixed: false, held: true }
}

/// The table, in `Act` order.
pub const ACTIONS: &[Def] = &[
    d(Act::NewScene, "new_scene", G, "New scene", &["Ctrl+N"], ALT),
    d(Act::OpenScene, "open_scene", G, "Open a scene", &["Ctrl+O"], SHIFT | ALT),
    d(Act::Save, "save", G, "Save the scene", &["Ctrl+S"], EXACT),
    d(Act::SaveAs, "save_as", G, "Save the scene as", &["Ctrl+Shift+S"], EXACT),
    d(Act::SaveVersion, "save_version", G, "Save a new version", &["Ctrl+Alt+S"], SHIFT),
    d(Act::Import, "import", G, "Import images or a sequence", &["Ctrl+I"], ALT),
    d(Act::Settings, "settings", G, "Open the settings", &["Ctrl+Comma"], SHIFT | ALT),
    d(Act::Quit, "quit", G, "Quit Gear Comp", &["Ctrl+Q"], SHIFT | ALT),
    d(Act::Undo, "undo", G, "Undo the last change", &["Ctrl+Z"], ALT),
    d(Act::Redo, "redo", G, "Redo the change", &["Ctrl+Y", "Ctrl+Shift+Z"], ALT),
    fixed(Act::Copy, "copy", G, "Copy (nodes, curve keys)", &["Ctrl+C"], EXACT),
    fixed(Act::Cut, "cut", G, "Cut (nodes)", &["Ctrl+X"], EXACT),
    fixed(Act::Paste, "paste", G, "Paste (nodes, curve keys)", &["Ctrl+V"], EXACT),
    d(Act::RenderWrite, "render_write", G, "Render the selected Write", &["F7"], EXACT),
    d(Act::ShortcutList, "shortcut_list", G, "List of the keyboard shortcuts", &["F1"], ANY),
    d(Act::FullScreen, "full_screen", G, "Full screen on / off", &["F11"], ANY),
    d(Act::Thumbnails, "thumbnails", G, "Node thumbnails on / off", &["Alt+T"], SHIFT),
    d(Act::Recompose, "recompose", G, "Team base tree (Recompose) under the selected Read", &["Alt+A"], SHIFT),
    d(Act::LightMixer, "light_mixer", G, "Light Mixer under the selected Read", &["Alt+L"], SHIFT),
    d(Act::Proxy, "proxy", G, "Viewer proxy on / off", &["Ctrl+P"], EXACT),
    d(Act::InPoint, "in_point", G, "Set the in point at the current frame", &["I"], SHIFT),
    d(Act::OutPoint, "out_point", G, "Set the out point at the current frame", &["O"], SHIFT),
    // (Shift no longer ignored: Alt+Shift+X runs a script file; Ctrl+Alt+X is the system's Cut)
    d(Act::ClearInOut, "clear_in_out", G, "Clear the in and out points", &["Alt+X"], CTRL),
    d(Act::CloseScene, "close_scene", G, "Close the scene (its tab)", &["Ctrl+W"], EXACT),
    d(Act::NextScene, "next_scene", G, "Next scene tab", &["Ctrl+T", "Ctrl+PageDown"], EXACT),
    d(Act::PrevScene, "prev_scene", G, "Previous scene tab", &["Ctrl+PageUp"], EXACT),
    d(Act::NewSession, "new_session", G, "New session (another Gear Comp window, empty scene)", &["Ctrl+Shift+N"], EXACT),
    d(Act::NextPanel, "next_panel", G, "Keyboard to the next panel", &["Ctrl+Alt+Backtick"], EXACT),
    d(Act::PrevPanel, "prev_panel", G, "Keyboard to the previous panel", &["Ctrl+Shift+Alt+Backtick"], EXACT),
    on_hold(Act::PanelMenu, "panel_menu", G, "Held over a panel: its right-click menu", &["Space"]),
    d(Act::RunScriptFile, "run_script_file", G, "Run a script file", &["Alt+Shift+X"], EXACT),
    d(Act::NodeList, "node_list", NG, "Node list at the mouse (create a node)", &["Tab"], ANY),
    d(Act::FrameNodes, "frame_nodes", NG, "Frame the selected nodes", &["F"], SHIFT),
    d(Act::GraphOneToOne, "graph_one_to_one", NG, "Graph at 100 % around the mouse", &["Home"], ANY),
    d(Act::FindNode, "find_node", NG, "Find a node by name, label or type", &["Ctrl+F"], SHIFT),
    d(Act::NodeColour, "node_colour", NG, "Colour of the selected nodes", &["C"], EXACT),
    d(Act::Backdrop, "backdrop", NG, "Backdrop at the mouse", &["Shift+B"], EXACT),
    d(Act::Note, "note", NG, "Sticky note at the mouse", &["Shift+N"], EXACT),
    d(Act::InsertDot, "insert_dot", NG, "Dot below the selected node", &["Period"], SHIFT),
    d(Act::SnapToGrid, "snap_to_grid", NG, "Snap the selection to the grid (Shift: every node)", &["Backslash"], ANY),
    d(Act::SelectAll, "select_all", NG_ROTO, "Select all (nodes, points)", &["Ctrl+A"], EXACT),
    d(Act::DeleteNodes, "delete_nodes", NG, "Delete the selected nodes or note", &["Delete"], ANY),
    d(Act::ConnectSelection, "connect_selection", NG, "Connect the selection to the last clicked node (Shift: its main input)", &["Alt+Y"], EXACT),
    fixed(Act::TapOrCutY, "tap_or_cut", NG, "Tapped: connect the selection · held: cut wires by dragging", &["Y"], SHIFT),
    d(Act::HideInputWires, "hide_input_wires", NG, "Hide the input wires of the selection", &["Alt+H"], EXACT),
    d(Act::HideMaskWire, "hide_mask_wire", NG, "Hide the mask wire of the selection", &["Alt+Shift+H"], EXACT),
    d(Act::Thumbnail, "thumbnail", NG, "Thumbnail on the selected nodes", &["T"], SHIFT),
    d(Act::Disable, "disable", NG, "Disable the selected nodes", &["D"], CTRL | SHIFT),
    d(Act::DuplicateLinked, "duplicate_linked", NG, "Duplicate the selection as linked copies", &["Alt+D"], EXACT),
    d(Act::GroupSelection, "group_selection", NG, "Group the selected nodes", &["Ctrl+G"], EXACT),
    d(Act::OpenGroup, "open_group", NG, "Open the selected group / back out of the group", &["Ctrl+Enter"], EXACT),
    d(Act::ExpandGroup, "expand_group", NG, "Expand the selected group into its nodes", &["Ctrl+Alt+G"], EXACT),
    d(Act::LiveGroup, "live_group", NG, "LiveGroup from the selection", &["Ctrl+L"], EXACT),
    d(Act::Precomp, "precomp", NG, "Precomp the selected nodes", &["Ctrl+Shift+P"], EXACT),
    d(Act::CopyAsClones, "copy_as_clones", NG, "Copy the selection as clones", &["Ctrl+K"], EXACT),
    d(Act::ForceClone, "force_clone", NG, "Copy as clones, Reads too (force clone)", &["Ctrl+Alt+Shift+K"], EXACT),
    d(Act::Declone, "declone", NG, "Declone the selected clones", &["Alt+Shift+K"], EXACT),
    d(Act::GizmoToGroup, "gizmo_to_group", NG, "Convert the selected gizmo to a group", &["Ctrl+Shift+G"], EXACT),
    d(Act::CopyToGroup, "copy_to_group", NG, "Copy the selected nodes into a new group", &["Ctrl+Alt+Shift+G"], EXACT),
    d(Act::ViewerInput1, "viewer_input_1", NG, "Viewer input 1 (over the graph: connect the selected node)", &["1"], SHIFT),
    d(Act::ViewerInput2, "viewer_input_2", NG, "Viewer input 2 (over the graph: connect the selected node)", &["2"], SHIFT),
    d(Act::ViewerInput3, "viewer_input_3", NG, "Viewer input 3 (over the graph: connect the selected node)", &["3"], SHIFT),
    d(Act::ViewerInput4, "viewer_input_4", NG, "Viewer input 4 (over the graph: connect the selected node)", &["4"], SHIFT),
    d(Act::ViewerInput5, "viewer_input_5", NG, "Viewer input 5 (over the graph: connect the selected node)", &["5"], SHIFT),
    d(Act::ViewerInput6, "viewer_input_6", NG, "Viewer input 6 (over the graph: connect the selected node)", &["6"], SHIFT),
    d(Act::ViewerInput7, "viewer_input_7", NG, "Viewer input 7 (over the graph: connect the selected node)", &["7"], SHIFT),
    d(Act::ViewerInput8, "viewer_input_8", NG, "Viewer input 8 (over the graph: connect the selected node)", &["8"], SHIFT),
    d(Act::ViewerInput9, "viewer_input_9", NG, "Viewer input 9 (over the graph: connect the selected node)", &["9"], SHIFT),
    d(Act::AlignColumn, "align_column", NG_ROTO, "Align in a column (same axis)", &["Ctrl+Alt+C"], EXACT),
    d(Act::AlignRow, "align_row", NG_ROTO, "Align in a row", &["Ctrl+Alt+R"], EXACT),
    d(Act::AlignLeft, "align_left", NG_ROTO, "Align left edges", &["Ctrl+Alt+Left"], EXACT),
    d(Act::AlignRight, "align_right", NG_ROTO, "Align right edges", &["Ctrl+Alt+Right"], EXACT),
    d(Act::AlignTop, "align_top", NG_ROTO, "Align top edges", &["Ctrl+Alt+Up"], EXACT),
    d(Act::AlignBottom, "align_bottom", NG_ROTO, "Align bottom edges", &["Ctrl+Alt+Down"], EXACT),
    d(Act::DistributeH, "distribute_h", NG_ROTO, "Distribute horizontally", &["Ctrl+Alt+Shift+H"], EXACT),
    d(Act::DistributeV, "distribute_v", NG_ROTO, "Distribute vertically", &["Ctrl+Alt+Shift+V"], EXACT),
    d(Act::NodeAbove, "node_above", NG, "Select the node above (its main input)", &["Up"], EXACT),
    d(Act::NodeBelow, "node_below", NG, "Select the node below", &["Down"], EXACT),
    d(Act::NodeAboveAdd, "node_above_add", NG, "Add the node above to the selection", &["Shift+Up"], EXACT),
    d(Act::NodeBelowAdd, "node_below_add", NG, "Add the node below to the selection", &["Shift+Down"], EXACT),
    d(Act::SelectConnected, "select_connected", NG, "Select every node connected to the selection", &["Ctrl+Alt+A"], EXACT),
    d(Act::NodeInfo, "node_info", NG, "Node info (type, format, channels, frame range, files)", &["Alt+I"], EXACT),
    d(Act::FileNames, "file_names", NG, "Show / hide the file names of Reads and Writes", &["Q"], EXACT),
    d(Act::CommandBox, "command_box", NG, "Command box: create a node by its name or run a Python line", &["X"], EXACT),
    d(Act::AutoPlace, "auto_place", NG, "Auto-place the selected nodes", &["L"], EXACT),
    d(Act::SplayLast, "splay_last", NG, "Splay the selection onto the last selected node", &["U"], EXACT),
    d(Act::SplayFirst, "splay_first", NG, "Splay the selection onto the first selected node", &["Shift+U"], EXACT),
    d(Act::SplayLastA, "splay_last_a", NG, "Splay the selection onto the last selected node's A input", &["Alt+U"], EXACT),
    d(Act::SplayFirstA, "splay_first_a", NG, "Splay the selection onto the first selected node's A input", &["Alt+Shift+U"], EXACT),
    d(Act::ConnectBackwardA, "connect_backward_a", NG, "Connect the last clicked node into the A input of the others", &["Alt+Shift+Y"], EXACT),
    d(Act::SwapAB, "swap_ab", NG, "Swap the A and B inputs", &["Shift+X"], EXACT),
    d(Act::MoveUpBranch, "move_up_branch", NG, "Move the node up its branch", &["Ctrl+Up"], EXACT),
    d(Act::MoveDownBranch, "move_down_branch", NG, "Move the node down its branch", &["Ctrl+Down"], EXACT),
    d(Act::DuplicateBranch, "duplicate_branch", NG, "Duplicate the selection as a new branch", &["Alt+B"], EXACT),
    d(Act::BookmarkToggle, "bookmark_toggle", NG, "Bookmark the selected nodes (again: take the bookmark off)", &["Ctrl+Shift+B"], EXACT),
    d(Act::BookmarkList, "bookmark_list", NG, "List of the bookmarked nodes (jump to one)", &["J"], EXACT),
    d(Act::SaveLocation1, "save_location_1", NG, "Save graph location 1", &["Ctrl+F7"], EXACT),
    d(Act::SaveLocation2, "save_location_2", NG, "Save graph location 2", &["Ctrl+F8"], EXACT),
    d(Act::SaveLocation3, "save_location_3", NG, "Save graph location 3", &["Ctrl+F9"], EXACT),
    d(Act::SaveLocation4, "save_location_4", NG, "Save graph location 4", &["Ctrl+F10"], EXACT),
    d(Act::GoToLocation1, "go_to_location_1", NG, "Go back to graph location 1", &["Shift+F7"], EXACT),
    d(Act::GoToLocation2, "go_to_location_2", NG, "Go back to graph location 2", &["Shift+F8"], EXACT),
    d(Act::GoToLocation3, "go_to_location_3", NG, "Go back to graph location 3", &["Shift+F9"], EXACT),
    d(Act::GoToLocation4, "go_to_location_4", NG, "Go back to graph location 4", &["Shift+F10"], EXACT),
    // fixed: the digit is the zoom, and a key of the user's would stand for all ten of them
    fixed(Act::ZoomInSet, "zoom_in_set", NG_VW, "Zoom in to 100 % … 900 %", &["Ctrl+1", "Ctrl+2", "Ctrl+3", "Ctrl+4", "Ctrl+5", "Ctrl+6", "Ctrl+7", "Ctrl+8", "Ctrl+9"], EXACT),
    fixed(Act::ZoomOutSet, "zoom_out_set", NG_VW, "Zoom out to 100 % … 1/9 (0: 1/10)", &["Alt+1", "Alt+2", "Alt+3", "Alt+4", "Alt+5", "Alt+6", "Alt+7", "Alt+8", "Alt+9", "Alt+0"], EXACT),
    d(Act::VersionUp, "version_up", NG, "Version up of the selected Reads and Writes", &["Alt+Up"], EXACT),
    d(Act::VersionDown, "version_down", NG, "Version down of the selected Reads and Writes", &["Alt+Down"], EXACT),
    d(Act::VersionLatest, "version_latest", NG, "Latest version of the selected Reads and Writes", &["Alt+Shift+Up"], EXACT),
    d(Act::NextCamera, "next_camera", NG, "Next camera of the selected Reads and Writes", &["Alt+Right"], EXACT),
    d(Act::PrevCamera, "prev_camera", NG, "Previous camera of the selected Reads and Writes", &["Alt+Left"], EXACT),
    d(Act::ReplaceInPaths, "replace_in_paths", NG, "Search and replace in file paths", &["Ctrl+Shift+Slash", "Ctrl+Shift+Questionmark", "Ctrl+Questionmark"], EXACT),
    d(Act::UdimImport, "udim_import", NG, "Import a UDIM texture set", &["Ctrl+Shift+U"], EXACT),
    // the system turns Ctrl+Alt+V into a Paste event (files_ui.rs reads it with Ctrl and Alt held)
    fixed(Act::PasteValues, "paste_values", NG, "Paste the copied node's values onto the selected nodes", &["Ctrl+Alt+V"], EXACT),
    d(Act::ExprLinks, "expr_links", NG, "Expression links on / off", &["Alt+E"], EXACT),
    d(Act::FitImage, "fit_image", VW, "Fit the image to the viewer", &["F"], EXACT),
    d(Act::ImageOneToOne, "image_one_to_one", VW, "Image at 100 % around the mouse", &["H"], EXACT),
    d(Act::AlphaChannel, "alpha_channel", VW, "Alpha channel on / off", &["A"], EXACT),
    d(Act::Compare, "compare", VW, "Compare with the previous version on / off", &["C", "Shift+W"], EXACT),
    d(Act::View3dToggle, "view_3d", VW, "3D view on / off", &["Tab"], ANY),
    d(Act::Region, "region", VW, "Render region on / off", &["Alt+R"], EXACT),
    d(Act::LightMixCompare, "light_mix_compare", VW, "Light Mixer: compare with the original render", &["Backslash"], ANY),
    d(Act::PrevView, "previous_view", VW, "Previous view of the scene (stereo, multi-view)", &["Semicolon"], EXACT),
    d(Act::NextView, "next_view", VW, "Next view of the scene (stereo, multi-view)", &["Quote"], EXACT),
    d(Act::BrushAdd, "brush_add", VW, "Brush adds (back from remove or refine)", &["D"], EXACT),
    fixed(Act::BrushOpacity, "brush_opacity", VW, "Brush opacity 10 to 100 % (two quick digits: 45 %)", &["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"], EXACT),
    d(Act::MaskWand, "mask_wand", MK, "Mask: magic wand", &["W"], EXACT),
    d(Act::MaskPen, "mask_pen", MK, "Mask: pen", &["P"], EXACT),
    d(Act::MaskRect, "mask_rect", MK, "Mask: rectangle selection", &["M"], EXACT),
    d(Act::MaskShape, "mask_shape", MK, "Mask: rectangle, ellipse, lasso in turn", &["Shift+M"], EXACT),
    d(Act::MatteRefine, "matte_refine", VW, "Matte: refine brush", &["R"], EXACT),
    d(Act::DeleteAnnotation, "delete_annotation", VW, "Delete the selected annotation", &["Delete", "Backspace"], ANY),
    d(Act::ViewerFill, "viewer_fill", VW, "Fill the viewer with the image (cut on one side)", &["Shift+H"], EXACT),
    d(Act::ZoomLock, "zoom_lock", VW, "Lock the zoom: a new image or scene keeps it", &["Alt+Z"], EXACT),
    // the 2D viewer's display tools (viewer2d.rs): M is the Mask's rectangle, S the RotoPaint
    // clone and [ ] the brush size where these are read, hence Alt+M, Shift+S and Alt+↑ / ↓
    d(Act::MatteOverlay, "matte_overlay", VW, "Matte overlay on / off", &["Alt+M"], EXACT),
    d(Act::ViewerBar, "viewer_bar", VW, "Viewer bar on / off", &["Alt+Up"], EXACT),
    d(Act::InfoBar, "info_bar", VW, "Info bar on / off", &["Alt+Down"], EXACT),
    d(Act::Overlays, "overlays", VW, "Overlays and handles on / off", &["Q"], EXACT),
    d(Act::SwapCompare, "swap_a_b", VW, "Swap A and B of the comparison", &["Enter"], EXACT),
    d(Act::PrevB, "previous_b", VW, "Previous B of the comparison", &["Shift+Up"], EXACT),
    d(Act::NextB, "next_b", VW, "Next B of the comparison", &["Shift+Down"], EXACT),
    d(Act::ViewerSettings, "viewer_settings", VW, "Viewer settings", &["Shift+S"], EXACT),
    d(Act::InputProcess, "input_process", VW, "Input process on / off", &["Alt+P"], EXACT),
    d(Act::PixelAspect, "pixel_aspect", VW, "Pixel aspect on / off (anamorphic images)", &["Ctrl+Shift+P"], EXACT),
    d(Act::Frame3d, "frame_3d", V3, "Frame the scene", &["F"], SHIFT | CTRL),
    d(Act::Select3d, "select_3d", V3, "Pick nodes in the 3D view on / off", &["S"], EXACT),
    d(Act::ViewTop, "view_top", V3, "Top view", &["C"], EXACT),
    d(Act::ViewBottom, "view_bottom", V3, "Bottom view", &["Shift+C"], EXACT),
    d(Act::ViewLeft, "view_left", V3, "Left view", &["X"], EXACT),
    d(Act::ViewRight, "view_right", V3, "Right view", &["Shift+X"], EXACT),
    d(Act::ViewFront, "view_front", V3, "Front view", &["Z"], EXACT),
    d(Act::ViewBack, "view_back", V3, "Back view", &["Shift+Z"], EXACT),
    d(Act::ViewPerspective, "view_perspective", V3, "Back to the perspective view", &["V"], EXACT),
    d(Act::HandleTranslate, "handle_translate", V3, "Translate handle on the selected object", &["W"], EXACT),
    d(Act::HandleRotate, "handle_rotate", V3, "Rotate handle on the selected object", &["E"], EXACT),
    d(Act::HandleScale, "handle_scale", V3, "Scale handle on the selected object", &["R"], EXACT),
    d(Act::SoftSelection, "soft_selection", V3, "Soft selection on / off (held + drag: its radius)", &["N"], EXACT),
    d(Act::View3dSettings, "view_3d_settings", V3, "3D view settings", &["Shift+S"], EXACT),
    d(Act::LockCamera, "lock_camera", V3, "Lock the view to the camera looked through", &["Ctrl+L"], EXACT),
    d(Act::PlayPause, "play_pause", TL, "Play / pause", &["Space"], SHIFT),
    d(Act::PlayBackward, "play_backward", TL, "Play backwards", &["J"], SHIFT),
    d(Act::Stop, "stop", TL, "Pause", &["K"], SHIFT),
    d(Act::PlayForward, "play_forward", TL, "Play", &["L"], SHIFT),
    d(Act::PrevFrame, "prev_frame", TL, "Previous frame", &["Left"], EXACT),
    d(Act::NextFrame, "next_frame", TL, "Next frame", &["Right"], EXACT),
    d(Act::GoToIn, "go_to_in", TL, "Go to the in point", &["Home"], SHIFT),
    d(Act::GoToOut, "go_to_out", TL, "Go to the out point", &["End"], SHIFT),
    d(Act::PrevKey, "prev_key", TL, "Previous key of the selected node", &["Alt+Left"], EXACT),
    d(Act::NextKey, "next_key", TL, "Next key of the selected node", &["Alt+Right"], EXACT),
    d(Act::PrevDoubt, "prev_doubt", TL, "Previous frame a Matte doubts", &["Alt+Shift+Left"], EXACT),
    d(Act::NextDoubt, "next_doubt", TL, "Next frame a Matte doubts", &["Alt+Shift+Right"], EXACT),
    d(Act::FirstDoubt, "first_doubt", TL, "First frame a Matte doubts", &["Alt+Shift+Home"], EXACT),
    d(Act::ClearIn, "clear_in", TL, "Clear the in point only", &["Alt+I"], EXACT),
    d(Act::ClearOut, "clear_out", TL, "Clear the out point only", &["Alt+O"], EXACT),
    d(Act::HalfwayIn, "halfway_in", TL, "Half-way to the in point", &["Ctrl+Left"], EXACT),
    d(Act::HalfwayOut, "halfway_out", TL, "Half-way to the out point", &["Ctrl+Right"], EXACT),
    d(Act::SkipBack, "skip_back", TL, "Skip frames back (count in the viewer settings)", &["Shift+Left"], EXACT),
    d(Act::SkipOn, "skip_on", TL, "Skip frames on (count in the viewer settings)", &["Shift+Right"], EXACT),
    // the numeric keypad's arrows (Num Lock off): read before ← / →, which they also are
    d(Act::NudgeBack, "nudge_back", TL, "Nudge one frame back (numeric keypad)", &["NumpadLeft"], EXACT),
    d(Act::NudgeOn, "nudge_on", TL, "Nudge one frame on (numeric keypad)", &["NumpadRight"], EXACT),
    d(Act::NudgeSkipBack, "nudge_skip_back", TL, "Nudge back by the skipped frames (numeric keypad)", &["Shift+NumpadLeft"], EXACT),
    d(Act::NudgeSkipOn, "nudge_skip_on", TL, "Nudge on by the skipped frames (numeric keypad)", &["Shift+NumpadRight"], EXACT),
    d(Act::BrushToggle, "brush", PT, "Paint on the image on / off (brush)", &["B"], EXACT),
    d(Act::BrushEraser, "brush_eraser", PT, "Brush eraser", &["E"], EXACT),
    d(Act::BrushSwap, "brush_swap", VW, "Brush: swap add / remove", &["X"], EXACT),
    d(Act::BrushClone, "brush_clone", PT, "RotoPaint: clone brush, or the active tool's next mode", &["S"], EXACT),
    d(Act::BrushSmaller, "brush_smaller", PT, "Smaller brush (Shift: softer)", &["OpenBracket"], ANY),
    d(Act::BrushBigger, "brush_bigger", PT, "Bigger brush (Shift: harder)", &["CloseBracket"], ANY),
    d(Act::RotoBezier, "roto_bezier", RT, "Roto: draw a shape (again: the next shape tool)", &["V"], SHIFT),
    d(Act::RotoFinish, "roto_finish", RT, "Roto: finish the shape", &["Q"], SHIFT),
    d(Act::RotoTangents, "roto_tangents", RT, "Smooth point, longer tangents (Shift: sharp corner)", &["Z"], SHIFT),
    d(Act::RotoFeather, "roto_feather", RT, "Roto: push the feather out (Shift: no feather)", &["E"], SHIFT),
    d(Act::DeletePoints, "delete_points", RT, "Delete the selected points", &["Delete", "Backspace"], ANY),
    d(Act::RotoNextMode, "roto_next_mode", RT, "Roto: next shape tool while one is on", &["S"], EXACT),
    d(Act::RotoTransform, "roto_transform", RT, "Roto: transform box or jack", &["T"], EXACT),
    d(Act::PaintDodgeBurn, "paint_dodge_burn", RP, "RotoPaint: dodge / burn in turn", &["D"], EXACT),
    d(Act::PaintBlurSharpen, "paint_blur_sharpen", RP, "RotoPaint: blur / sharpen / smear in turn", &["X"], EXACT),
    d(Act::PaintOnion, "paint_onion", RP, "RotoPaint: clone onion skin on / off", &["T"], EXACT),
    d(Act::FrameCurves, "frame_curves", CE_DS, "Frame the curves", &["F"], SHIFT | CTRL),
    d(Act::DeleteKeys, "delete_keys", CE_DS, "Delete the selected keys", &["Delete", "Backspace"], ANY),
    d(Act::CatmullRom, "catmull_rom", CE_DS, "Catmull-Rom on the selected keys", &["R"], EXACT),
    d(Act::SelectAllKeys, "select_all_keys", CE_DS, "Select every key shown", &["Ctrl+A"], EXACT),
    d(Act::CopyExpression, "copy_expression", CE, "Copy the picked setting's expression", &["Ctrl+E"], EXACT),
    d(Act::CopyLink, "copy_link", CE, "Copy a link to the picked setting", &["Ctrl+L"], EXACT),
    // (the system's copy key with Shift: it comes as a copy, not as a key)
    fixed(Act::CopyCurve, "copy_curve", CE, "Copy the picked setting's curve", &["Ctrl+Shift+C"], EXACT),
    d(Act::OpenDopeSheet, "open_dope_sheet", OG, "Open the Dope Sheet", &["Alt+D"], EXACT),
    d(Act::RunScript, "run_script", SE, "Run the script", &["Ctrl+Enter"], SHIFT | ALT),
    d(Act::NewViewer, "new_viewer", G, "New viewer", &["Ctrl+Shift+I"], EXACT),
    d(Act::FloatViewer, "float_viewer", VW, "Viewer in a window of its own", &["Backtick"], SHIFT),
    d(Act::PauseViewer, "pause_viewer", VW, "Pause the viewer (it keeps its image)", &["P"], EXACT),
    d(Act::UpdateViewer, "update_viewer", VW, "Update the paused viewer once", &["U"], EXACT),
    d(Act::BroadcastMonitor, "broadcast_monitor", G, "Broadcast monitor on / off (screen in the Settings)", &["Ctrl+U"], EXACT),
    d(Act::NodeBuffer, "node_buffer", G, "Node buffer: keep the selected nodes' output in memory", &["Ctrl+B"], EXACT),
    d(Act::Flipbook, "flipbook", G, "Flipbook of the selected node", &["Alt+F"], EXACT),
    d(Act::CloseAllPanels, "close_all_panels", G, "Close all properties panels", &["Ctrl+Shift+A"], EXACT),
    d(Act::SelectOpenPanels, "select_open_panels", PR, "Select the nodes whose panels are open", &["Ctrl+A"], EXACT),
    d(Act::ClosePanel, "close_panel", PR, "Close the properties panel shown (mouse over it)", &["Escape"], EXACT),
    d(Act::ScriptPrevious, "script_previous", SE, "Previous script of the history", &["Ctrl+OpenBracket"], ALT),
    d(Act::ScriptNext, "script_next", SE, "Next script of the history", &["Ctrl+CloseBracket"], ALT),
    d(Act::IndentLines, "indent_lines", SE, "Indent the lines", &["Ctrl+Shift+CloseBracket"], ALT),
    d(Act::DedentLines, "dedent_lines", SE, "Dedent the lines", &["Ctrl+Shift+OpenBracket"], ALT),
    d(Act::CommentLines, "comment_lines", SE, "Comment / uncomment the lines", &["Ctrl+Slash"], SHIFT | ALT),
];

/// Number of actions.
pub const COUNT: usize = ACTIONS.len();

impl Act {
    pub fn def(self) -> &'static Def {
        &ACTIONS[self as usize]
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Combo {
    pub ctrl: bool,
    pub shift: bool,
    pub alt: bool,
    pub key: egui::Key,
    /// The key of the numeric keypad (its arrows, Num Lock off), not the one of the same name.
    pub pad: bool,
}

/// The keypad digit whose key, Num Lock off, is this arrow.
fn pad_digit(key: egui::Key) -> Option<egui::Key> {
    use egui::Key as K;
    match key {
        K::ArrowLeft => Some(K::Num4),
        K::ArrowRight => Some(K::Num6),
        K::ArrowUp => Some(K::Num8),
        K::ArrowDown => Some(K::Num2),
        _ => None,
    }
}

/// Whether a key event comes from the numeric keypad: an arrow whose place on the keyboard is a
/// keypad digit (the keypad gives the same place as the top row's digits).
pub fn from_pad(key: egui::Key, physical: Option<egui::Key>) -> bool {
    pad_digit(key).is_some_and(|d| physical == Some(d))
}

impl Combo {
    pub fn parse(s: &str) -> Option<Combo> {
        let mut c = Combo { ctrl: false, shift: false, alt: false, key: egui::Key::Escape, pad: false };
        let mut key = None;
        for part in s.split('+').map(str::trim) {
            match part {
                "Ctrl" => c.ctrl = true,
                "Shift" => c.shift = true,
                "Alt" => c.alt = true,
                k => {
                    key = match k.strip_prefix("Numpad").and_then(egui::Key::from_name).filter(|k| pad_digit(*k).is_some()) {
                        Some(k) => {
                            c.pad = true;
                            Some(k)
                        }
                        None => egui::Key::from_name(k),
                    }
                }
            }
        }
        c.key = key?;
        Some(c)
    }

    /// Saved text ("Ctrl+Shift+S", "Ctrl+Comma"): read back by `parse`.
    pub fn text(&self) -> String {
        if self.pad {
            return self.with_key(&format!("Numpad{}", self.key.name()));
        }
        self.with_key(self.key.name())
    }

    /// Shown text ("Ctrl+,", "Ctrl+Alt+←").
    pub fn label(&self) -> String {
        use egui::Key as K;
        let k = match self.key {
            K::ArrowLeft => "←",
            K::ArrowRight => "→",
            K::ArrowUp => "↑",
            K::ArrowDown => "↓",
            K::Minus => "-",
            k if k.symbol_or_name().chars().count() == 1 => k.symbol_or_name(),
            k => k.name(),
        };
        if self.pad {
            return self.with_key(&format!("Numpad {k}"));
        }
        self.with_key(k)
    }

    fn with_key(&self, key: &str) -> String {
        let mut s = String::new();
        for (on, n) in [(self.ctrl, "Ctrl+"), (self.shift, "Shift+"), (self.alt, "Alt+")] {
            if on {
                s.push_str(n);
            }
        }
        s + key
    }

    fn mods(&self) -> u8 {
        (if self.shift { SHIFT } else { 0 }) | (if self.ctrl { CTRL } else { 0 }) | (if self.alt { ALT } else { 0 })
    }

    /// The combination was just pressed (exact modifiers).
    pub fn pressed(&self, i: &egui::InputState) -> bool {
        self.pressed_loose(i, EXACT)
    }

    /// The key was just pressed with the combination's modifiers; those of `loose` that it does
    /// not name may be held or not. A key whose character depends on the keyboard layout
    /// (\ is AltGr+8 on some, . is Shift+; on others) also matches its typed character.
    pub fn pressed_loose(&self, i: &egui::InputState, loose: u8) -> bool {
        if !mods_fit(self.mods(), loose, held(i.modifiers)) {
            return false;
        }
        i.events.iter().any(|e| matches!(e, egui::Event::Key { key, physical_key, pressed: true, .. } if self.hit(*key, *physical_key)))
            || typed(self.key).is_some_and(|ch| i.events.iter().any(|e| matches!(e, egui::Event::Text(t) if t == ch)))
    }
}

impl Combo {
    /// Whether a key event (`key`, `physical`) is this combination's key: a keypad key only
    /// from the keypad; a key of the same name from either (the keypad's arrows also step).
    fn hit(&self, key: egui::Key, physical: Option<egui::Key>) -> bool {
        key_hit(self.key, key, physical) && (!self.pad || from_pad(key, physical))
    }
}

/// The modifiers held (bits).
fn held(m: egui::Modifiers) -> u8 {
    (if m.shift { SHIFT } else { 0 }) | (if m.command { CTRL } else { 0 }) | (if m.alt { ALT } else { 0 })
}

/// Every modifier a key names is held; the others are not, unless `loose`.
fn mods_fit(want: u8, loose: u8, held: u8) -> bool {
    held & want == want && held & !want & !loose == 0
}

/// The character typed by the layout-dependent keys the shortcuts use.
fn typed(key: egui::Key) -> Option<&'static str> {
    match key {
        egui::Key::Backslash => Some("\\"),
        egui::Key::Period => Some("."),
        _ => None,
    }
}

/// Whether a key event (`key`, `physical`) is the shortcut's `want`. The bracket and slash keys
/// also match by their place on the keyboard (layouts that type them with AltGr or have none),
/// and a bracket also as the brace Shift makes of it on some layouts.
fn key_hit(want: egui::Key, key: egui::Key, physical: Option<egui::Key>) -> bool {
    use egui::Key as K;
    if key == want {
        return true;
    }
    match want {
        K::OpenBracket => key == K::OpenCurlyBracket || physical == Some(want),
        K::CloseBracket => key == K::CloseCurlyBracket || physical == Some(want),
        K::Slash => physical == Some(want),
        _ => false,
    }
}

/// Two keys, each with the modifiers it ignores: true when some modifier state fires both. A
/// keypad arrow and the arrow of the same name are two keys: where both are read, the keypad's
/// action is read first (the timeline's nudges before ← / →).
fn overlap(a: (Combo, u8), b: (Combo, u8)) -> bool {
    let (am, bm) = (a.0.mods(), b.0.mods());
    a.0.key == b.0.key && a.0.pad == b.0.pad && am & !(bm | b.1) == 0 && bm & !(am | a.1) == 0
}

/// The user's keys over the table's defaults.
#[derive(Clone, PartialEq, Debug)]
pub struct Keymap {
    over: [Option<Combo>; COUNT],
}

impl Default for Keymap {
    fn default() -> Self {
        Keymap::DEFAULT
    }
}

impl Keymap {
    pub const DEFAULT: Keymap = Keymap { over: [None; COUNT] };

    /// From the preferences (action id → key text); unknown ids and keys are left out, and a
    /// fixed action keeps its keys.
    pub fn from_map(map: &BTreeMap<String, String>) -> Keymap {
        let mut k = Keymap::DEFAULT;
        for (id, text) in map {
            if let (Some(def), Some(c)) = (ACTIONS.iter().find(|a| a.id == id && !a.fixed), Combo::parse(text)) {
                k.over[def.act as usize] = Some(c);
            }
        }
        k
    }

    /// The keys of the action (the user's one, or the defaults).
    pub fn combos(&self, a: Act) -> Vec<Combo> {
        match self.over[a as usize] {
            Some(c) => vec![c],
            None => a.def().keys.iter().filter_map(|k| Combo::parse(k)).collect(),
        }
    }

    pub fn matches(&self, i: &egui::InputState, a: Act) -> bool {
        let loose = a.def().loose;
        self.combos(a).iter().any(|c| c.pressed_loose(i, loose))
    }

    /// Shown keys: "Delete / Backspace", "0 … 9".
    pub fn label(&self, a: Act) -> String {
        let c = self.combos(a);
        match c.len() {
            0 => "—".into(),
            n if n > 4 => format!("{} … {}", c[0].label(), c[n - 1].label()),
            _ => c.iter().map(Combo::label).collect::<Vec<_>>().join(" / "),
        }
    }

    /// What already takes `c` where `who` is read: an action, or the node a creation key makes.
    /// `who` itself is skipped (giving an action its own key again is no clash).
    pub fn clash(&self, node_keys: &BTreeMap<String, String>, who: Who, c: Combo) -> Option<Holder> {
        let (ctx, loose, held): (&[Context], u8, bool) = match who {
            Who::Act(a) => (a.def().ctx, a.def().loose, a.def().held),
            Who::Node(_) => (NG, EXACT, false),
            Who::Anywhere => (G, EXACT, false),
        };
        for def in ACTIONS {
            if who == Who::Act(def.act) || !def.ctx.iter().any(|x| ctx.iter().any(|y| x.meets(*y))) || def.held != held {
                continue;
            }
            if self.combos(def.act).into_iter().any(|k| overlap((k, def.loose), (c, loose))) {
                return Some(Holder::Act(def.act));
            }
        }
        if !held && ctx.iter().any(|x| x.meets(Context::NodeGraph)) {
            for (name, k) in node_keys {
                if who == Who::Node(name) {
                    continue;
                }
                if Combo::parse(k).is_some_and(|k| overlap((k, EXACT), (c, loose))) {
                    return Some(Holder::Node(name.clone()));
                }
            }
        }
        None
    }

    /// The user gave the action a key of their own.
    pub fn is_set(&self, a: Act) -> bool {
        self.over[a as usize].is_some()
    }

    /// Whether the key `c` fires the action.
    pub fn fires(&self, a: Act, c: &Combo) -> bool {
        self.combos(a).into_iter().any(|k| overlap((k, a.def().loose), (*c, EXACT)))
    }
}

/// Who asks for a key in the clash check.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Who<'a> {
    Act(Act),
    /// A node creation key (node name).
    Node(&'a str),
    /// A key read everywhere (a script's menu entry).
    Anywhere,
}

/// What holds a key.
#[derive(Clone, PartialEq, Debug)]
pub enum Holder {
    Act(Act),
    /// The creation key of this node.
    Node(String),
}

static KEYMAP: RwLock<Keymap> = RwLock::new(Keymap::DEFAULT);
static SUSPENDED: AtomicBool = AtomicBool::new(false);

/// The keys of the preferences become the ones that fire.
pub fn install(map: &BTreeMap<String, String>) {
    if let Ok(mut k) = KEYMAP.write() {
        *k = Keymap::from_map(map);
    }
}

/// The keys in use.
pub fn keymap() -> Keymap {
    KEYMAP.read().map(|k| k.clone()).unwrap_or_default()
}

/// At the start of a frame: while a key field of the editor waits for a key, no shortcut fires
/// (the key pressed is the one given, not a command).
pub fn note_capturing(ctx: &egui::Context) {
    SUSPENDED.store(capturing(ctx), Ordering::Relaxed);
}

/// The action's key was just pressed (with the modifiers it accepts).
pub fn pressed(i: &egui::InputState, a: Act) -> bool {
    !SUSPENDED.load(Ordering::Relaxed) && KEYMAP.read().is_ok_and(|k| k.matches(i, a))
}

/// Like `pressed`, and the key is taken out of the frame's input (a text box does not get it).
pub fn consume(i: &mut egui::InputState, a: Act) -> bool {
    if !pressed(i, a) {
        return false;
    }
    let (combos, loose) = (keymap().combos(a), a.def().loose);
    i.events.retain(|e| match e {
        egui::Event::Key { key, physical_key, pressed: true, modifiers, .. } => !combos.iter().any(|c| c.hit(*key, *physical_key) && mods_fit(c.mods(), loose, held(*modifiers))),
        _ => true,
    });
    true
}

/// Whether a key event fires the action. Brackets and the backtick are also matched on their
/// place on the keyboard (`physical`), so that Shift (which turns [ into {) or another layout
/// still finds them; letters only on their letter (Ctrl+W stays W on any layout).
pub fn event_fires(a: Act, key: egui::Key, physical: Option<egui::Key>, m: egui::Modifiers) -> bool {
    use egui::Key as K;
    if SUSPENDED.load(Ordering::Relaxed) {
        return false;
    }
    let shifted = |k: K| match k {
        K::OpenBracket => Some(K::OpenCurlyBracket),
        K::CloseBracket => Some(K::CloseCurlyBracket),
        _ => None,
    };
    let by_place = |k: K| matches!(k, K::OpenBracket | K::CloseBracket | K::Backtick);
    let loose = a.def().loose;
    keymap().combos(a).iter().any(|c| mods_fit(c.mods(), loose, held(m)) && (!c.pad || from_pad(key, physical)) && (c.key == key || shifted(c.key) == Some(key) || (by_place(c.key) && physical == Some(c.key))))
}

/// The key of a held action, when it is a bare key (no Ctrl / Shift / Alt).
pub fn held_key(a: Act) -> Option<egui::Key> {
    keymap().combos(a).into_iter().find(|c| c.mods() == 0).map(|c| c.key)
}

/// The action's first key, as shown beside a menu entry.
pub fn menu_label(a: Act) -> String {
    keymap().combos(a).first().map_or_else(String::new, Combo::label)
}

/// `text`, a translated label naming its action's key as `{}` in brackets ("Frame ({})"), with
/// the key the user gave `act`: a label that wrote the default key stayed wrong once it was
/// changed in Settings.
pub fn with_key(text: &str, act: Act) -> String {
    key_in_label(text, &menu_label(act))
}

/// `text` with `key` in its `{}`; an action without a key loses the empty brackets.
fn key_in_label(text: &str, key: &str) -> String {
    let s = crate::i18n::fill(text, &[&key]);
    if key.is_empty() {
        s.replace(" ()", "").replace("（）", "")
    } else {
        s
    }
}

/// The key field of the shortcut editor (Settings) waiting for a key: its node's name or its
/// action's id, kept in the context's data between frames.
pub const WAIT_ID: &str = "shortcut_wait";

/// A key field of the shortcut editor is waiting for a key: Esc is its cancel, not a window's.
pub fn capturing(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<String>(egui::Id::new(WAIT_ID)).is_some())
}

/// Next key pressed (with its modifiers) for the editor; Esc: cancel, consumed so that it closes
/// no window.
pub fn capture(ui: &egui::Ui) -> Option<Option<Combo>> {
    if ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
        return Some(None);
    }
    ui.input(|i| {
        i.events.iter().find_map(|e| match e {
            egui::Event::Key { key: egui::Key::Escape, pressed: true, .. } => Some(None),
            egui::Event::Key { key, physical_key, pressed: true, modifiers, .. } => Some(Some(Combo { ctrl: modifiers.command, shift: modifiers.shift, alt: modifiers.alt, key: *key, pad: from_pad(*key, *physical_key) })),
            _ => None,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A label shows the key the action has now; without a key, no empty brackets.
    #[test]
    fn labels_name_the_key_in_use() {
        assert_eq!(key_in_label("Frame ({})", "Shift+F"), "Frame (Shift+F)");
        assert_eq!(key_in_label("Frame ({})", ""), "Frame");
        assert_eq!(key_in_label("変形（{}）", ""), "変形");
        assert_eq!(with_key("Frame ({})", Act::FrameCurves), format!("Frame ({})", menu_label(Act::FrameCurves)));
    }

    fn input(key: egui::Key, modifiers: egui::Modifiers) -> egui::InputState {
        input_at(key, None, modifiers)
    }

    fn input_at(key: egui::Key, physical_key: Option<egui::Key>, modifiers: egui::Modifiers) -> egui::InputState {
        let raw = egui::RawInput { events: vec![egui::Event::ModifiersChanged(modifiers), egui::Event::Key { key, physical_key, pressed: true, repeat: false, modifiers }], ..Default::default() };
        egui::InputState::default().begin_pass(raw, false, 1.0, Default::default())
    }

    fn mods(ctrl: bool, shift: bool, alt: bool) -> egui::Modifiers {
        egui::Modifiers { alt, ctrl, shift, mac_cmd: false, command: ctrl }
    }

    /// The script editor's bracket and slash keys fire from their place on the keyboard too, and
    /// are taken out of the input (the code does not get them).
    #[test]
    fn script_keys_by_place() {
        let k = Keymap::DEFAULT;
        // a layout typing another character on the bracket keys
        assert!(k.matches(&input_at(egui::Key::Num5, Some(egui::Key::OpenBracket), mods(true, false, false)), Act::ScriptPrevious));
        assert!(k.matches(&input_at(egui::Key::Exclamationmark, Some(egui::Key::Slash), mods(true, false, false)), Act::CommentLines));
        assert!(!k.matches(&input_at(egui::Key::Num5, Some(egui::Key::Num5), mods(true, false, false)), Act::ScriptPrevious));
        assert_eq!(Combo::parse("Ctrl+Shift+CloseBracket").unwrap().label(), "Ctrl+Shift+]");
        let mut i = input_at(egui::Key::CloseCurlyBracket, Some(egui::Key::CloseBracket), mods(true, true, false));
        assert!(!consume(&mut i, Act::ScriptNext));
        assert!(consume(&mut i, Act::IndentLines));
        assert!(!i.events.iter().any(|e| matches!(e, egui::Event::Key { .. })));
    }

    /// The keypad's arrows (Num Lock off) are keys of their own: they fire the nudges, which the
    /// arrows of the arrow keys do not; ← / → still fire from the keypad too (the timeline reads
    /// the nudges first).
    #[test]
    fn keypad_arrows_are_keys_of_their_own() {
        use egui::Key as K;
        let k = Keymap::DEFAULT;
        let none = egui::Modifiers::NONE;
        let pad_left = input_at(K::ArrowLeft, Some(K::Num4), none);
        let left = input_at(K::ArrowLeft, Some(K::ArrowLeft), none);
        assert!(k.matches(&pad_left, Act::NudgeBack));
        assert!(!k.matches(&left, Act::NudgeBack));
        assert!(k.matches(&left, Act::PrevFrame) && k.matches(&pad_left, Act::PrevFrame));
        // the top row's 4 has the keypad 4's place too, but is no arrow
        assert!(!k.matches(&input_at(K::Num4, Some(K::Num4), none), Act::NudgeBack));
        assert!(k.matches(&input_at(K::ArrowRight, Some(K::Num6), mods(false, true, false)), Act::NudgeSkipOn));
        let c = Combo::parse("Shift+NumpadLeft").unwrap();
        assert!(c.pad && c.shift && c.key == K::ArrowLeft);
        assert_eq!(c.text(), "Shift+NumpadLeft");
        assert_eq!(c.label(), "Shift+Numpad ←");
        assert!(!Combo::parse("Left").unwrap().pad);
        // consumed from the keypad only
        let mut i = input_at(K::ArrowLeft, Some(K::ArrowLeft), none);
        assert!(!consume(&mut i, Act::NudgeBack));
        let mut i = input_at(K::ArrowLeft, Some(K::Num4), none);
        assert!(consume(&mut i, Act::NudgeBack));
        assert!(!i.events.iter().any(|e| matches!(e, egui::Event::Key { .. })));
    }

    #[test]
    fn text_round_trip() {
        for s in ["G", "Shift+B", "Ctrl+Alt+K", "F5", "Ctrl+Comma", "Ctrl+Alt+Left", "Backslash", "Period", "OpenBracket"] {
            assert_eq!(Combo::parse(s).unwrap().text(), s);
        }
        assert_eq!(Combo::parse("Ctrl+Comma").unwrap().label(), "Ctrl+,");
        assert_eq!(Combo::parse("Ctrl+Alt+Left").unwrap().label(), "Ctrl+Alt+←");
        assert_eq!(Combo::parse("Backslash").unwrap().label(), "\\");
    }

    #[test]
    fn the_table_is_in_order_with_unique_ids() {
        for (k, a) in ACTIONS.iter().enumerate() {
            assert_eq!(a.act as usize, k, "{}", a.id);
            assert!(!a.keys.is_empty() && a.keys.iter().all(|k| Combo::parse(k).is_some()), "{}", a.id);
            assert_eq!(ACTIONS.iter().filter(|b| b.id == a.id).count(), 1, "{}", a.id);
        }
    }

    /// The defaults are the keys the interface always had, with the modifiers it always accepted.
    #[test]
    fn defaults_are_the_keys_of_before() {
        let k = Keymap::DEFAULT;
        let none = egui::Modifiers::NONE;
        use egui::Key as K;
        let cases: &[(Act, K, egui::Modifiers, bool)] = &[
            (Act::Save, K::S, mods(true, false, false), true),
            (Act::Save, K::S, mods(true, true, false), false),
            (Act::SaveAs, K::S, mods(true, true, false), true),
            (Act::SaveVersion, K::S, mods(true, false, true), true),
            (Act::SaveVersion, K::S, mods(true, true, true), true),
            (Act::NewScene, K::N, mods(true, false, false), true),
            (Act::NewScene, K::N, mods(true, true, false), false),
            (Act::OpenScene, K::O, mods(true, true, false), true),
            (Act::Import, K::I, mods(true, false, false), true),
            (Act::Settings, K::Comma, mods(true, false, false), true),
            (Act::Quit, K::Q, mods(true, false, false), true),
            (Act::Redo, K::Y, mods(true, false, false), true),
            (Act::Redo, K::Z, mods(true, true, false), true),
            (Act::Undo, K::Z, mods(true, false, false), true),
            (Act::Undo, K::Z, mods(true, true, false), false),
            (Act::FullScreen, K::F11, none, true),
            (Act::Thumbnails, K::T, mods(false, false, true), true),
            (Act::Thumbnails, K::T, mods(true, false, true), false),
            (Act::Recompose, K::A, mods(false, false, true), true),
            (Act::Recompose, K::A, mods(true, false, true), false),
            (Act::SelectAll, K::A, mods(true, false, true), false),
            (Act::NodeAbove, K::ArrowUp, none, true),
            (Act::NodeAbove, K::ArrowUp, mods(false, true, false), false),
            (Act::NodeBelow, K::ArrowDown, none, true),
            (Act::NodeAboveAdd, K::ArrowUp, mods(false, true, false), true),
            (Act::NodeBelowAdd, K::ArrowDown, mods(false, true, false), true),
            (Act::SelectConnected, K::A, mods(true, false, true), true),
            (Act::NodeInfo, K::I, mods(false, false, true), true),
            (Act::InPoint, K::I, mods(false, false, true), false),
            (Act::FileNames, K::Q, none, true),
            (Act::CommandBox, K::X, none, true),
            (Act::LightMixer, K::L, mods(false, false, true), true),
            (Act::Proxy, K::P, mods(true, false, false), true),
            (Act::InPoint, K::I, none, true),
            (Act::InPoint, K::I, mods(false, true, false), true),
            (Act::OutPoint, K::O, mods(false, true, false), true),
            (Act::InPoint, K::I, mods(true, false, false), false),
            (Act::ClearInOut, K::X, mods(false, false, true), true),
            (Act::ClearInOut, K::X, mods(false, true, true), false),
            (Act::RunScriptFile, K::X, mods(false, true, true), true),
            (Act::RunScriptFile, K::X, mods(false, false, true), false),
            (Act::VersionUp, K::ArrowUp, mods(false, false, true), true),
            (Act::VersionUp, K::ArrowUp, mods(false, true, true), false),
            (Act::VersionLatest, K::ArrowUp, mods(false, true, true), true),
            (Act::VersionDown, K::ArrowDown, mods(false, false, true), true),
            (Act::NextCamera, K::ArrowRight, mods(false, false, true), true),
            (Act::PrevCamera, K::ArrowLeft, mods(false, false, true), true),
            (Act::PrevCamera, K::ArrowLeft, mods(true, false, true), false),
            (Act::ReplaceInPaths, K::Slash, mods(true, true, false), true),
            (Act::ReplaceInPaths, K::Questionmark, mods(true, true, false), true),
            (Act::ReplaceInPaths, K::Slash, mods(true, false, false), false),
            (Act::UdimImport, K::U, mods(true, true, false), true),
            (Act::UdimImport, K::U, mods(false, true, false), false),
            (Act::ExprLinks, K::E, mods(false, false, true), true),
            (Act::ExprLinks, K::E, none, false),
            (Act::Backdrop, K::B, mods(false, true, false), true),
            (Act::Backdrop, K::B, none, false),
            (Act::Note, K::N, mods(false, true, false), true),
            (Act::NodeColour, K::C, none, true),
            (Act::FrameNodes, K::F, none, true),
            (Act::FrameNodes, K::F, mods(false, true, false), true),
            (Act::FrameNodes, K::F, mods(true, false, false), false),
            (Act::FindNode, K::F, mods(true, false, false), true),
            (Act::SnapToGrid, K::Backslash, none, true),
            (Act::SnapToGrid, K::Backslash, mods(false, true, false), true),
            (Act::InsertDot, K::Period, none, true),
            (Act::InsertDot, K::Period, mods(false, false, true), false),
            (Act::NodeList, K::Tab, mods(true, false, false), true),
            (Act::GraphOneToOne, K::Home, none, true),
            (Act::SelectAll, K::A, mods(true, false, false), true),
            (Act::DeleteNodes, K::Delete, none, true),
            (Act::ConnectSelection, K::Y, mods(false, false, true), true),
            (Act::ConnectSelection, K::Y, mods(false, true, true), false),
            (Act::ConnectBackwardA, K::Y, mods(false, true, true), true),
            (Act::AutoPlace, K::L, none, true),
            (Act::AutoPlace, K::L, mods(false, true, false), false),
            (Act::SplayLast, K::U, none, true),
            (Act::SplayFirst, K::U, mods(false, true, false), true),
            (Act::SplayLastA, K::U, mods(false, false, true), true),
            (Act::SplayFirstA, K::U, mods(false, true, true), true),
            (Act::SwapAB, K::X, mods(false, true, false), true),
            (Act::MoveUpBranch, K::ArrowUp, mods(true, false, false), true),
            (Act::MoveDownBranch, K::ArrowDown, mods(true, false, false), true),
            (Act::DuplicateBranch, K::B, mods(false, false, true), true),
            (Act::Thumbnail, K::T, none, true),
            (Act::Disable, K::D, none, true),
            (Act::Disable, K::D, mods(false, false, true), false),
            (Act::DuplicateLinked, K::D, mods(false, false, true), true),
            (Act::ViewerInput1, K::Num1, none, true),
            (Act::ViewerInput2, K::Num2, mods(false, true, false), true),
            // Ctrl / Alt + digit: the set zooms
            (Act::ViewerInput2, K::Num2, mods(true, false, false), false),
            (Act::ViewerInput3, K::Num3, mods(false, true, false), true),
            (Act::ViewerInput4, K::Num4, mods(false, false, true), false),
            (Act::ViewerInput4, K::Num4, none, true),
            (Act::BookmarkToggle, K::B, mods(true, true, false), true),
            (Act::BookmarkToggle, K::B, mods(false, true, false), false),
            (Act::BookmarkList, K::J, none, true),
            (Act::SaveLocation1, K::F7, mods(true, false, false), true),
            (Act::SaveLocation4, K::F10, mods(true, false, false), true),
            (Act::GoToLocation2, K::F8, mods(false, true, false), true),
            (Act::GoToLocation3, K::F9, mods(false, true, false), true),
            (Act::SaveLocation2, K::F8, none, false),
            (Act::GoToLocation4, K::F10, mods(false, true, false), true),
            (Act::SaveLocation3, K::F9, mods(true, false, false), true),
            (Act::GoToLocation1, K::F7, mods(false, true, false), true),
            (Act::RenderWrite, K::F7, mods(true, false, false), false),
            (Act::ZoomOutSet, K::Num0, mods(false, false, true), true),
            (Act::ZoomInSet, K::Num9, mods(true, false, false), true),
            (Act::ZoomInSet, K::Num0, mods(true, false, false), false),
            (Act::ZoomInSet, K::Num2, mods(false, false, true), false),
            (Act::ViewerFill, K::H, mods(false, true, false), true),
            (Act::ZoomLock, K::Z, mods(false, false, true), true),
            (Act::ViewerInput5, K::Num5, none, true),
            (Act::ViewerInput6, K::Num6, none, true),
            (Act::ViewerInput7, K::Num7, none, true),
            (Act::ViewerInput8, K::Num8, none, true),
            (Act::ViewerInput9, K::Num9, mods(false, true, false), true),
            (Act::NewViewer, K::I, mods(true, true, false), true),
            (Act::Import, K::I, mods(true, true, false), false),
            (Act::FloatViewer, K::Backtick, none, true),
            (Act::PauseViewer, K::P, none, true),
            (Act::UpdateViewer, K::U, none, true),
            (Act::BroadcastMonitor, K::U, mods(true, false, false), true),
            (Act::NodeBuffer, K::B, mods(true, false, false), true),
            (Act::Flipbook, K::F, mods(false, false, true), true),
            (Act::FrameNodes, K::F, mods(false, false, true), false),
            (Act::CloseAllPanels, K::A, mods(true, true, false), true),
            (Act::SelectAll, K::A, mods(true, true, false), false),
            (Act::SelectOpenPanels, K::A, mods(true, false, false), true),
            (Act::AlignLeft, K::ArrowLeft, mods(true, false, true), true),
            (Act::AlignColumn, K::C, mods(true, false, true), true),
            (Act::AlignRight, K::ArrowRight, mods(true, false, true), true),
            (Act::AlignTop, K::ArrowUp, mods(true, false, true), true),
            (Act::AlignBottom, K::ArrowDown, mods(true, false, true), true),
            (Act::DistributeH, K::H, mods(true, true, true), true),
            (Act::DistributeV, K::V, mods(true, true, true), true),
            (Act::AlignRow, K::R, mods(true, true, true), false),
            (Act::HideMaskWire, K::H, mods(false, true, true), true),
            (Act::HideInputWires, K::H, mods(false, false, true), true),
            (Act::HideInputWires, K::H, mods(false, true, true), false),
            (Act::FitImage, K::F, none, true),
            (Act::FitImage, K::F, mods(false, true, false), false),
            (Act::ImageOneToOne, K::H, none, true),
            (Act::AlphaChannel, K::A, none, true),
            (Act::Compare, K::W, mods(false, true, false), true),
            (Act::Compare, K::C, none, true),
            (Act::View3dToggle, K::Tab, none, true),
            (Act::ViewTop, K::C, none, true),
            (Act::ViewBottom, K::C, mods(false, true, false), true),
            (Act::ViewTop, K::C, mods(false, true, false), false),
            (Act::LockCamera, K::L, mods(true, false, false), true),
            (Act::View3dSettings, K::S, mods(false, true, false), true),
            (Act::ViewLeft, K::X, none, true),
            (Act::ViewRight, K::X, mods(false, true, false), true),
            (Act::ViewFront, K::Z, none, true),
            (Act::ViewFront, K::Z, mods(true, false, false), false),
            (Act::ViewBack, K::Z, mods(false, true, false), true),
            (Act::ViewPerspective, K::V, none, true),
            (Act::HandleTranslate, K::W, none, true),
            (Act::HandleRotate, K::E, none, true),
            (Act::HandleScale, K::R, none, true),
            (Act::SoftSelection, K::N, none, true),
            (Act::LightMixCompare, K::Backslash, mods(true, false, true), true),
            (Act::PrevView, K::Semicolon, none, true),
            (Act::NextView, K::Quote, none, true),
            (Act::NextView, K::Quote, mods(false, true, false), false),
            (Act::BrushAdd, K::D, none, true),
            (Act::MaskWand, K::W, none, true),
            (Act::MaskPen, K::P, none, true),
            (Act::MaskShape, K::M, mods(false, true, false), true),
            (Act::MaskRect, K::M, none, true),
            (Act::MatteRefine, K::R, none, true),
            (Act::Region, K::R, mods(false, false, true), true),
            (Act::DeleteAnnotation, K::Backspace, none, true),
            (Act::Frame3d, K::F, mods(false, true, false), true),
            (Act::Select3d, K::S, none, true),
            (Act::PlayPause, K::Space, none, true),
            (Act::PlayBackward, K::J, none, true),
            (Act::Stop, K::K, none, true),
            (Act::PlayForward, K::L, none, true),
            (Act::PrevFrame, K::ArrowLeft, none, true),
            (Act::NextFrame, K::ArrowRight, none, true),
            // Shift+← / → skip several frames: no longer one frame
            (Act::NextFrame, K::ArrowRight, mods(false, true, false), false),
            (Act::PrevFrame, K::ArrowLeft, mods(false, true, false), false),
            (Act::GoToIn, K::Home, none, true),
            (Act::GoToOut, K::End, none, true),
            (Act::PrevKey, K::ArrowLeft, mods(false, false, true), true),
            (Act::NextKey, K::ArrowRight, mods(false, false, true), true),
            (Act::PrevFrame, K::ArrowLeft, mods(false, false, true), false),
            (Act::PrevDoubt, K::ArrowLeft, mods(false, true, true), true),
            (Act::NextDoubt, K::ArrowRight, mods(false, true, true), true),
            (Act::FirstDoubt, K::Home, mods(false, true, true), true),
            (Act::ClearIn, K::I, mods(false, false, true), true),
            (Act::ClearIn, K::I, none, false),
            (Act::ClearOut, K::O, mods(false, false, true), true),
            (Act::HalfwayIn, K::ArrowLeft, mods(true, false, false), true),
            (Act::HalfwayOut, K::ArrowRight, mods(true, false, false), true),
            (Act::SkipBack, K::ArrowLeft, mods(false, true, false), true),
            (Act::SkipOn, K::ArrowRight, mods(false, true, false), true),
            (Act::SkipOn, K::ArrowRight, none, false),
            (Act::NudgeBack, K::ArrowLeft, none, true),
            (Act::NudgeOn, K::ArrowRight, none, true),
            (Act::NudgeSkipBack, K::ArrowLeft, mods(false, true, false), true),
            (Act::NudgeSkipOn, K::ArrowRight, mods(false, true, false), true),
            (Act::NudgeSkipOn, K::ArrowRight, none, false),
            (Act::MatteOverlay, K::M, mods(false, false, true), true),
            (Act::MatteOverlay, K::M, none, false),
            (Act::ViewerBar, K::ArrowUp, mods(false, false, true), true),
            (Act::InfoBar, K::ArrowDown, mods(false, false, true), true),
            (Act::Overlays, K::Q, none, true),
            (Act::SwapCompare, K::Enter, none, true),
            (Act::SwapCompare, K::Enter, mods(true, false, false), false),
            (Act::PrevB, K::ArrowUp, mods(false, true, false), true),
            (Act::NextB, K::ArrowDown, mods(false, true, false), true),
            (Act::ViewerSettings, K::S, mods(false, true, false), true),
            (Act::ViewerSettings, K::S, none, false),
            (Act::InputProcess, K::P, mods(false, false, true), true),
            (Act::PixelAspect, K::P, mods(true, true, false), true),
            (Act::PixelAspect, K::P, mods(true, false, false), false),
            (Act::BrushToggle, K::B, none, true),
            (Act::BrushToggle, K::B, mods(false, true, false), false),
            (Act::BrushEraser, K::E, none, true),
            (Act::BrushSwap, K::X, none, true),
            (Act::BrushClone, K::S, none, true),
            (Act::BrushSmaller, K::OpenBracket, mods(false, true, false), true),
            (Act::BrushBigger, K::CloseBracket, none, true),
            (Act::RotoBezier, K::V, none, true),
            (Act::RotoFinish, K::Q, none, true),
            (Act::RotoTangents, K::Z, mods(false, true, false), true),
            (Act::RotoFeather, K::E, none, true),
            (Act::DeletePoints, K::Backspace, none, true),
            (Act::RotoNextMode, K::S, none, true),
            (Act::RotoNextMode, K::S, mods(false, true, false), false),
            (Act::RotoTransform, K::T, none, true),
            (Act::PaintDodgeBurn, K::D, none, true),
            (Act::PaintDodgeBurn, K::D, mods(true, false, false), false),
            (Act::PaintBlurSharpen, K::X, none, true),
            (Act::PaintOnion, K::T, none, true),
            (Act::FrameCurves, K::F, none, true),
            (Act::DeleteKeys, K::Delete, none, true),
            (Act::CatmullRom, K::R, none, true),
            (Act::CatmullRom, K::R, mods(true, false, false), false),
            (Act::SelectAllKeys, K::A, mods(true, false, false), true),
            (Act::CopyExpression, K::E, mods(true, false, false), true),
            (Act::CopyLink, K::L, mods(true, false, false), true),
            (Act::OpenDopeSheet, K::D, mods(false, false, true), true),
            (Act::OpenDopeSheet, K::D, none, false),
            (Act::RunScript, K::Enter, mods(true, false, false), true),
            (Act::GroupSelection, K::G, mods(true, false, false), true),
            (Act::GroupSelection, K::G, mods(true, false, true), false),
            (Act::ExpandGroup, K::G, mods(true, false, true), true),
            (Act::OpenGroup, K::Enter, mods(true, false, false), true),
            (Act::LiveGroup, K::L, mods(true, false, false), true),
            (Act::Precomp, K::P, mods(true, true, false), true),
            (Act::Precomp, K::P, mods(true, false, false), false),
            (Act::CopyAsClones, K::K, mods(true, false, false), true),
            (Act::ForceClone, K::K, mods(true, true, true), true),
            (Act::CopyAsClones, K::K, mods(true, true, true), false),
            (Act::Declone, K::K, mods(false, true, true), true),
            (Act::GizmoToGroup, K::G, mods(true, true, false), true),
            (Act::GizmoToGroup, K::G, mods(true, true, true), false),
            (Act::CopyToGroup, K::G, mods(true, true, true), true),
            (Act::GroupSelection, K::G, mods(true, true, false), false),
            (Act::ScriptPrevious, K::OpenBracket, mods(true, false, false), true),
            (Act::ScriptPrevious, K::OpenBracket, mods(true, true, false), false),
            (Act::ScriptNext, K::CloseBracket, mods(true, false, true), true),
            (Act::IndentLines, K::CloseCurlyBracket, mods(true, true, false), true),
            (Act::IndentLines, K::CloseBracket, mods(true, false, false), false),
            (Act::DedentLines, K::OpenBracket, mods(true, true, false), true),
            (Act::CommentLines, K::Slash, mods(true, false, false), true),
            (Act::CommentLines, K::Slash, mods(true, true, false), true),
            (Act::RenderWrite, K::F7, none, true),
            (Act::ShortcutList, K::F1, none, true),
            (Act::CloseScene, K::W, mods(true, false, false), true),
            (Act::CloseScene, K::W, mods(true, true, false), false),
            (Act::NextScene, K::T, mods(true, false, false), true),
            (Act::NextScene, K::PageDown, mods(true, false, false), true),
            (Act::NextScene, K::CloseBracket, mods(true, true, false), false),
            (Act::IndentLines, K::CloseBracket, mods(true, true, false), true),
            (Act::PrevScene, K::PageUp, mods(true, false, false), true),
            (Act::NewSession, K::N, mods(true, true, false), true),
            (Act::NewScene, K::N, mods(true, true, false), false),
            (Act::NextPanel, K::Backtick, mods(true, false, true), true),
            (Act::PrevPanel, K::Backtick, mods(true, true, true), true),
            (Act::NextPanel, K::Backtick, mods(true, true, true), false),
            (Act::PanelMenu, K::Space, none, true),
            (Act::ClosePanel, K::Escape, none, true),
            (Act::ClosePanel, K::Escape, mods(false, true, false), false),
        ];
        for &(a, key, m, want) in cases {
            // (a keypad action is pressed from the keypad)
            let i = if a.def().keys[0].contains("Numpad") { input_at(key, pad_digit(key), m) } else { input(key, m) };
            assert_eq!(k.matches(&i, a), want, "{a:?} {key:?} {m:?}");
        }
        // every rebindable action is covered above
        for def in ACTIONS.iter().filter(|d| !d.fixed) {
            assert!(cases.iter().any(|c| c.0 == def.act), "{} has no case", def.id);
        }
        // the shown keys of a few
        assert_eq!(k.label(Act::Redo), "Ctrl+Y / Ctrl+Shift+Z");
        assert_eq!(k.label(Act::BrushOpacity), "0 … 9");
        assert_eq!(k.label(Act::Settings), "Ctrl+,");
    }

    /// The table's own keys never fire two actions at once where both are read.
    #[test]
    fn defaults_do_not_clash() {
        let k = Keymap::DEFAULT;
        let nodes = crate::prefs::Prefs::default().node_keys;
        for def in ACTIONS {
            for c in k.combos(def.act) {
                // the action's loose modifiers count too: checked against every other action
                let held_by = ACTIONS
                    .iter()
                    .filter(|o| o.act != def.act && o.held == def.held && o.ctx.iter().any(|x| def.ctx.iter().any(|y| x.meets(*y))))
                    .find(|o| k.combos(o.act).into_iter().any(|kk| overlap((kk, o.loose), (c, def.loose))));
                assert!(held_by.is_none(), "{} {} / {}", def.id, c.text(), held_by.unwrap().id);
                assert_eq!(k.clash(&nodes, Who::Act(def.act), c), None, "{} {}", def.id, c.text());
            }
        }
        for (name, key) in &nodes {
            assert_eq!(k.clash(&nodes, Who::Node(name), Combo::parse(key).unwrap()), None, "{name}");
        }
    }

    #[test]
    fn a_user_key_changes_what_fires() {
        let mut map = BTreeMap::new();
        map.insert("frame_nodes".to_string(), "G".to_string());
        map.insert("copy".to_string(), "Ctrl+K".to_string()); // fixed: ignored
        map.insert("no_such_action".to_string(), "K".to_string());
        let k = Keymap::from_map(&map);
        assert!(!k.matches(&input(egui::Key::F, egui::Modifiers::NONE), Act::FrameNodes));
        assert!(k.matches(&input(egui::Key::G, egui::Modifiers::NONE), Act::FrameNodes));
        // the Shift the action always ignored stays ignored with the new key
        assert!(k.matches(&input(egui::Key::G, mods(false, true, false)), Act::FrameNodes));
        assert!(!k.matches(&input(egui::Key::G, mods(true, false, false)), Act::FrameNodes));
        assert_eq!(k.combos(Act::Copy), vec![Combo::parse("Ctrl+C").unwrap()]);
        assert_eq!(k.label(Act::FrameNodes), "G");
        // an action of several keys gets the one key given
        map.insert("redo".to_string(), "Ctrl+R".to_string());
        let k = Keymap::from_map(&map);
        assert!(k.matches(&input(egui::Key::R, mods(true, false, false)), Act::Redo));
        assert!(!k.matches(&input(egui::Key::Y, mods(true, false, false)), Act::Redo));
        // the others keep theirs
        assert!(k.matches(&input(egui::Key::F, egui::Modifiers::NONE), Act::FitImage));
        assert!(k.matches(&input(egui::Key::Z, mods(true, false, false)), Act::Undo));
    }

    #[test]
    fn a_key_in_use_is_refused() {
        let k = Keymap::DEFAULT;
        let nodes = crate::prefs::Prefs::default().node_keys;
        let c = |s| Combo::parse(s).unwrap();
        // the same context
        assert_eq!(k.clash(&nodes, Who::Act(Act::Backdrop), c("C")), Some(Holder::Act(Act::NodeColour)));
        // a Global key against an action of any context, and the other way
        assert_eq!(k.clash(&nodes, Who::Act(Act::FitImage), c("Ctrl+S")), Some(Holder::Act(Act::Save)));
        assert_eq!(k.clash(&nodes, Who::Act(Act::Save), c("H")), Some(Holder::Act(Act::ImageOneToOne)));
        // a node creation key, with the actions and the other way
        assert_eq!(k.clash(&nodes, Who::Node("Blur"), c("Ctrl+F")), Some(Holder::Act(Act::FindNode)));
        assert_eq!(k.clash(&nodes, Who::Node("Blur"), c("Shift+F")), Some(Holder::Act(Act::FrameNodes)));
        assert_eq!(k.clash(&nodes, Who::Node("Blur"), c("Shift+I")), Some(Holder::Act(Act::InPoint)));
        assert_eq!(k.clash(&nodes, Who::Node("Blur"), c("B")), Some(Holder::Act(Act::BrushToggle)));
        assert_eq!(k.clash(&nodes, Who::Act(Act::Backdrop), c("G")), Some(Holder::Node("Grade".into())));
        assert_eq!(k.clash(&nodes, Who::Node("Blur"), c("G")), Some(Holder::Node("Grade".into())));
        // free where it is read: viewer keys are not graph keys
        assert_eq!(k.clash(&nodes, Who::Node("Blur"), c("H")), None);
        assert_eq!(k.clash(&nodes, Who::Node("Grade"), c("G")), None);
        assert_eq!(k.clash(&nodes, Who::Act(Act::FitImage), c("G")), None);
        assert_eq!(k.clash(&nodes, Who::Node("Blur"), c("Shift+C")), None);
        // a script's key is read everywhere: any action's key is refused
        assert_eq!(k.clash(&nodes, Who::Anywhere, c("Alt+R")), Some(Holder::Act(Act::Region)));
        assert_eq!(k.clash(&nodes, Who::Anywhere, c("Ctrl+Alt+P")), None);
        // a user key is checked like a default one, and frees its old key
        let mut map = BTreeMap::new();
        map.insert("fit_image".to_string(), "G".to_string());
        let k = Keymap::from_map(&map);
        assert_eq!(k.clash(&nodes, Who::Act(Act::AlphaChannel), c("G")), Some(Holder::Act(Act::FitImage)));
        assert_eq!(k.clash(&nodes, Who::Act(Act::AlphaChannel), c("F")), None);
    }

    /// Keys fire on a key event whatever Shift makes of [ and ], and the hold of Space
    /// shares its key with play / pause (a tap still plays) but not with a tapped key.
    #[test]
    fn scene_keys_follow_the_keyboard() {
        use egui::Key as K;
        let cs = mods(true, true, false);
        assert!(event_fires(Act::IndentLines, K::CloseCurlyBracket, Some(K::CloseBracket), cs));
        assert!(event_fires(Act::DedentLines, K::OpenCurlyBracket, None, cs));
        assert!(event_fires(Act::NextPanel, K::Quote, Some(K::Backtick), mods(true, false, true)));
        // a letter is never matched on its place: Ctrl+Z on another layout is not Ctrl+W
        assert!(!event_fires(Act::CloseScene, K::Z, Some(K::W), mods(true, false, false)));
        assert!(!event_fires(Act::NextScene, K::T, None, cs));
        assert_eq!(held_key(Act::PanelMenu), Some(K::Space));
        let k = Keymap::DEFAULT;
        let nodes = BTreeMap::new();
        let space = Combo::parse("Space").unwrap();
        assert_eq!(k.clash(&nodes, Who::Act(Act::PlayPause), space), None);
        assert_eq!(k.clash(&nodes, Who::Node("Blur"), space), None, "a tap passes at the release");
        assert_eq!(k.clash(&nodes, Who::Act(Act::FitImage), Combo::parse("Ctrl+W").unwrap()), Some(Holder::Act(Act::CloseScene)));
    }

}
