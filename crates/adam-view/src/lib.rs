//! gear-comp <file.exr> | --synthetic WxH
//! Viewer + node editor, phase 0.
//! Viewer: mouse pan, wheel zoom, F = fit, H = 1:1.
//! Graph: drag nodes, pull a wire from the output, right-click
//! to add, Delete, D = bypass, 1 = view the selected node.

/// Lines to stdout / stderr that never panic: when the reading end of a pipe has gone (a script
/// piping `--agent` output into `head`, a launcher that closed its stderr), the line is dropped
/// instead of stopping Gear Comp, as `println!` / `eprintln!` would.
macro_rules! say {
    ($($t:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stdout(), $($t)*);
    }};
}
macro_rules! note {
    ($($t:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr(), $($t)*);
    }};
}

// whether this build has the learned models (masks, the tracking guide), and what to say without
mod addons_ai;
mod agent_cli;
mod background;
mod capture;
pub use capture::help_text;
mod edge_task;
mod viewer_drag;
mod viewer2d;
mod corner_icon;
mod customize;
mod numfield;
mod psd_panel;
mod sam;
mod region;
mod merge_panel;
mod sections;
mod gutter;
mod assistant;
mod backup;
mod beta;
mod update;
mod update_ui;
mod cli_assistant;
mod guide_ui;
mod retime_ui;
mod chromakey_ui;
mod combo;
mod clamp_ui;
mod lightmix_ui;
mod ocio_ui;
mod expression_ui;
mod code_editor;
mod kernel_ui;
mod knob_gestures;
mod workflow_ui;
mod disk_cache_ui;
mod ofx_ui;
mod lens_ui;
mod stmap_ui;
mod cornerpin_ui;
mod planar_ui;
mod camtrack_ui;
mod geo3d_ui;
mod view3d_tools;
mod model_files;
mod track_guide;
mod tracker_ui;
mod matte_ui;
mod aicrypto_model;
mod aicrypto_hq;
mod aicrypto_ui;
mod addon_panels;
mod addons_menu;
mod addons_ui;
mod vectorblur_ui;
mod grid_ui;
mod gridwarp_ui;
mod dfilm_panel;
mod decal_panel;
mod texture_panel;
mod geo_ui;
mod flare_ui;
mod gear_theme;
mod icons;
mod theme;
mod histogram;
mod review;
mod score_mixer;
mod scopes;
mod compare;
mod exr_space_ui;
mod files_ui;
mod fine_view;
mod stereo_ui;
mod gpu;
mod gpu_lost;
mod gpu_use;
mod caustics_bake;
mod graph_ui;
mod addmix_ui;
mod zmerge_ui;
mod measure_ui;
mod bookmarks;
mod notes_ui;
mod annot_ui;
mod opening;
mod import_scene;
mod vignette_ui;
mod physical_flare_ui;
mod hshuffle_ui;
mod remove_ui;
mod grade_classic_ui;
mod grade_wheel_ui;
mod color_picker;
mod render_guard;
mod render_queue;
mod farm_ui;
mod anim_ui;
mod links_ui;
mod groups_ui;
mod curves_ui;
mod anim_copy;
mod dopesheet;
#[cfg(feature = "corpo")]
mod corpo;
mod i18n;
mod menus;
mod prefs;
mod oom;
mod ramp_ui;
mod roto_ui;
mod paint_tools;
mod scene_data;
mod scene_tabs;
mod script_host;
mod shortcuts;
mod splash;
mod titlebar;
mod thumbs;
mod timeline;
mod utility_ui;
mod text_ui;
mod toolsets;
mod viewers;
mod panels;
mod flipbook;

use crate::gutter::Gutter;
use adam_core::{level_count, level_size, tiles_covering};
use adam_engine::slices::Sliced;
use adam_engine::{DiskCache, Engine, Lifetime, NodeKind, PaintTool, Source, CRYPTO_MAX_IDS, NO_TILE, RGBA};
use eframe::egui;
use eframe::egui_wgpu::{self, WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};
use gpu::{GpuResources, Params, ViewerCallback, LUT_SIZE};
use graph_ui::GraphUi;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::i18n::{fill, t};
use crate::shortcuts::{self as keys, Act};

/// Brush measurement (GEAR_COMP_TEST_BRUSH): a simulated stroke is in progress.
static TEST_STROKE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// VRAM budget of the tile pool (MB), variable `GEAR_COMP_POOL_MB`, otherwise a share of the card.
fn pool_bytes() -> u64 {
    std::env::var("GEAR_COMP_POOL_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(prefs::default_vram_mb() as u64) * 1024 * 1024
}

/// The tile pool of this session: `pool_bytes`, smaller when other programs already hold so much
/// of the card `adapter` that it would not fit beside them (gpu_use::fit_pool), with the message
/// saying so. On the processor (lavapipe) the pool is the machine's memory: a quarter of it at
/// most, and the message says the window runs there.
fn session_pool(adapter: &wgpu::AdapterInfo) -> (u64, Option<String>) {
    let want = pool_bytes();
    if adam_engine::soft_gpu::is_cpu(adapter) {
        let pool = adam_engine::soft_gpu::default_pool_mb(want >> 20) << 20;
        adam_core::session_log::line("gpu", &format!("on the processor ({}): tile pool {} MB", adapter.name, pool >> 20));
        return (pool, Some(t("Gear Comp runs on the processor (no graphics card, or Settings > Run on the processor): the same images, many times slower.").into()));
    }
    match gpu_use::snapshot_now(&adapter.name).map(|s| gpu_use::fit_pool(want, &s)) {
        Some((p, Some(others))) => {
            adam_core::session_log::line("gpu", &format!("tile pool {} GB instead of {} GB: other programs hold {} GB of the card", gpu_use::gb(p), gpu_use::gb(want), gpu_use::gb(others)));
            let msg = fill(
                t("Other programs already use {} GB of the graphics card: Gear Comp keeps {} GB for its images this session instead of {} GB. Close them and restart Gear Comp to get it all back."),
                &[&gpu_use::gb(others), &gpu_use::gb(p), &gpu_use::gb(want)],
            );
            (p, Some(msg))
        }
        _ => (want, None),
    }
}

/// The window's adapter: the fastest kind of card first (discrete, integrated, other, virtual),
/// in the order wgpu lists them, then the processor (lavapipe), Microsoft's WARP last. With
/// `want_cpu` (Settings > Run on the processor), lavapipe, or the usual choice when it is missing.
fn pick_adapter(adapters: &[wgpu::Adapter], surface: Option<&wgpu::Surface<'_>>, want_cpu: bool) -> Result<wgpu::Adapter, String> {
    use adam_engine::soft_gpu;
    let fits: Vec<&wgpu::Adapter> = adapters.iter().filter(|a| surface.is_none_or(|s| a.is_surface_supported(s))).collect();
    if want_cpu {
        if let Some(a) = fits.iter().find(|a| soft_gpu::is_usable_cpu(&a.get_info())) {
            return Ok((*a).clone());
        }
        adam_core::session_log::line("gpu", &format!("Run on the processor is set, but {}: the graphics card is used", soft_gpu::missing_text()));
    }
    let rank = |a: &&wgpu::Adapter| {
        let i = a.get_info();
        match i.device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::Other => 2,
            wgpu::DeviceType::VirtualGpu => 3,
            wgpu::DeviceType::Cpu if soft_gpu::is_usable_cpu(&i) => 4,
            wgpu::DeviceType::Cpu => 5,
        }
    };
    fits.into_iter().min_by_key(rank).cloned().ok_or_else(|| "no graphics adapter can draw this window".to_string())
}

#[global_allocator]
static ALLOC: oom::Alloc = oom::Alloc;

/// Running a command-line mode (no window): a crash is reported without a dialog.
static HEADLESS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Crash: message and call stack in `crash.txt` of the data folder (`%LOCALAPPDATA%\GearComp`,
/// `~/.local/share/gear-comp`), and a window saying so (otherwise Gear Comp disappears silently); then the
/// process ends. A panic inside `adam_core::panics::recoverable` is only a line of the session log
/// (no call stack, no crash.txt: nothing crashed, and it may happen once per file a decoder chokes on).
fn install_crash_report() {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        // wgpu's panic on a lost device, caught by the engine: not a crash (gpu_lost.rs)
        if adam_engine::gpu_health::guard_active() {
            return;
        }
        // a panic Gear Comp recovers from on purpose (an AI model, an install step): a line of the log
        if adam_core::panics::recovering() {
            adam_core::session_log::try_line("recovered panic", &info.to_string());
            return;
        }
        let bt = std::backtrace::Backtrace::force_capture();
        let dir = adam_core::platform::data_dir();
        let _ = std::fs::create_dir_all(&dir);
        let file = dir.join("crash.txt");
        let gpu = prefs::gpu_vram_mb().map(|v| format!("{v} MB")).unwrap_or("?".into());
        let text = format!("Gear Comp {}\nGPU: {gpu}\n{info}\n\n{bt}\n", env!("CARGO_PKG_VERSION"));
        let _ = std::fs::write(&file, &text);
        adam_core::session_log::try_line("crash", &format!("{info}\nreport: {}", file.display()));
        default(info);
        crash_dialog(info, &file);
        // then the process ends, whichever thread panicked: Windows takes back all its memory
        // and the graphics card's at once (a worker's panic left the process running, its
        // memory held, behind a window saying Gear Comp had stopped)
        end_process_now(101);
    }));
}

/// Ends the process at once. On Windows without the DLLs' detach (`process::exit` from a worker
/// thread could wait there forever on a lock the crashed state holds: measured, the process
/// stayed); the report is already written.
fn end_process_now(code: u32) -> ! {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
        let _ = TerminateProcess(GetCurrentProcess(), code);
    }
    std::process::exit(code as i32)
}

/// The crash window of `install_crash_report`, when one can be shown.
fn crash_dialog(info: &std::panic::PanicHookInfo, file: &std::path::Path) {
    {
        // macOS shows dialogs from the main thread only: a worker's panic is reported in the
        // file and on stderr
        if cfg!(target_os = "macos") && std::thread::current().name() != Some("main") {
            return;
        }
        // command-line modes (--agent, --call, --mcp...): the report and stderr only, never a
        // window that waits for a click on the desktop of whoever runs the script
        // (the same for a window opened behind the others)
        if HEADLESS.load(std::sync::atomic::Ordering::Relaxed) || background::behind() {
            return;
        }
        let _ = rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Error)
            .set_title("Gear Comp")
            .set_description(crate::i18n::fill(
                crate::i18n::t("Gear Comp stopped:\n{}\n\nDetails: {}{}"),
                &[
                    &info,
                    &file.display(),
                    &backup::last_written()
                        .map(|b| {
                            crate::i18n::fill(crate::i18n::t("\n\nBackup (less than a minute old), offered at the next start:\n{}"), &[&b.display()])
                        })
                        .unwrap_or_default(),
                ],
            ))
            .show();
    }
}

/// Extensions of the images and videos Gear Comp reads, for the file dialogs.
pub(crate) const MEDIA_EXTS: &[&str] = &[
    "exr", "png", "jpg", "jpeg", "tif", "tiff", "dpx", "psd", "psb", "cr2", "cr3", "crw", "nef", "nrw", "arw", "srf", "sr2", "raf", "orf", "rw2",
    "pef", "dng", "iiq", "3fr", "fff", "erf", "mov", "mxf", "mp4", "m4v", "avi", "mkv", "mts", "m2ts", "webm", "braw", "r3d",
];

/// [`MEDIA_EXTS`] and the extensions the installed format plugins open (the plugins are loaded
/// on the first call).
pub(crate) fn media_exts() -> Vec<String> {
    let mut v: Vec<String> = MEDIA_EXTS.iter().map(|e| e.to_string()).collect();
    for e in adam_engine::format_plugins::extensions() {
        if !v.contains(&e) {
            v.push(e);
        }
    }
    v
}

/// Dialog filter extensions in both cases: file names are case-sensitive on Linux and macOS,
/// where `*.exr` alone would hide `SHOT.EXR`.
pub(crate) fn any_case<S: AsRef<str>>(exts: &[S]) -> Vec<String> {
    let mut v: Vec<String> = exts.iter().map(|e| e.as_ref().to_string()).collect();
    if !cfg!(windows) {
        v.extend(exts.iter().map(|e| e.as_ref().to_uppercase()));
    }
    v
}

/// A Write's output folder is looked up on disk at most this often (`refresh_write_issues`).
const WRITE_FOLDER_EVERY: std::time::Duration = std::time::Duration::from_secs(2);

/// Frames the read-ahead lists at most on a frame change: a range of two billion frames (an
/// animation range typed long) built a list of 8 GB each time, the window standing still for
/// seconds. Ten thousand frames ahead are far more than the RAM cache or the local copies hold.
const READ_AHEAD_LIST: usize = 10_000;

/// Urgent proxies bypass the RAM room check. With a zero budget the cache keeps only the
/// last entry, so decoding neighbours during a paused seek evicts the requested frame.
/// Only plan neighbours if they can be decoded or copied. The requested
/// frame still gets its urgent proxy even with both budgets at zero.
fn read_ahead(playing: bool, ram_budget: u64, mirror: impl FnOnce() -> bool) -> (usize, bool) {
    if playing || ram_budget > 0 {
        (48, true)
    } else {
        (1, mirror())
    }
}

/// The frames of `ia..=ib` in playing order from `cur` (direction `dir`), wrapping round, at
/// most `READ_AHEAD_LIST` of them.
fn read_ahead_order(cur: i32, dir: i8, (ia, ib): (i32, i32)) -> Vec<i32> {
    let len = (ib as i64 - ia as i64 + 1).max(1);
    let n = len.min(READ_AHEAD_LIST as i64);
    (0..n).map(|k| (ia as i64 + (cur as i64 - ia as i64 + k * dir as i64).rem_euclid(len)) as i32).collect()
}

/// What is wrong with a Write's output folder, from its resolved path: a warning when it is not
/// there (the render makes it) or cannot be written to; nothing for a path without a folder.
/// None while the folder has not been looked at yet (the look happens off the interface's
/// thread: a slow share never holds the window, see `adam_engine::issues::fs_state`).
fn write_folder_issues(resolved: &str) -> Option<Vec<adam_engine::Issue>> {
    let Some(dir) = Path::new(resolved).parent().filter(|d| !d.as_os_str().is_empty()) else { return Some(Vec::new()) };
    let shown = dir.display().to_string().replace('\\', "/");
    let s = adam_engine::issues::fs_state(&dir.to_string_lossy())?;
    Some(if !s.exists {
        vec![adam_engine::Issue::warning(format!("output folder does not exist: {shown} (made when rendering)"))]
    } else if !s.is_dir {
        vec![adam_engine::Issue::warning(format!("output folder is a file: {shown}"))]
    } else if s.readonly {
        vec![adam_engine::Issue::warning(format!("output folder is read-only: {shown}"))]
    } else {
        Vec::new()
    })
}

/// The file manager on the file (selected where the system can) if it exists, otherwise on the
/// nearest existing folder (####: the sequence folder).
pub(crate) fn open_in_explorer(path: &str) {
    let p = if cfg!(windows) { PathBuf::from(path.replace('/', "\\")) } else { PathBuf::from(path) };
    adam_core::platform::reveal_path(&p);
}

/// Mask brush settings.
struct Brush {
    on: bool,
    add: bool,
    size: f32,
    hardness: f32,
    opacity: f32,
    /// Keyboard opacity entry: (digit, instant) for "4" then "5" = 45 %.
    digit: Option<(u32, f64)>,
    /// Last painted point (Shift+click draws a straight line from this point).
    last_point: Option<[f32; 2]>,
    /// Alt+right-drag: size adjustment (horizontal) and hardness (vertical).
    resizing: bool,
    flow: f32,
    /// Red brush-tip preview: shown until this instant, at this place.
    preview_until: f64,
    preview_at: Option<egui::Pos2>,
    last_settings: [f32; 4],
    /// RotoPaint: tool, color (linear), clone source and offset (aligned).
    tool: PaintTool,
    color: [f32; 3],
    clone_src: Option<[f32; 2]>,
    clone_off: Option<[f32; 2]>,
    /// Clone: source frozen during a held Ctrl + click (image pixels).
    clone_hold: Option<[f32; 2]>,
    /// A stroke is in progress (dragging extends it).
    stroking: bool,
    /// RotoPaint: frames the strokes to come show on (Single: the frame they are painted on).
    lifetime: Lifetime,
    /// RotoPaint: the retouching brushes' settings, the clone's onion skin.
    extras: paint_tools::PaintExtras,
}

impl Brush {
    /// Lifetime of a stroke painted now, on `frame`.
    fn stroke_lifetime(&self, frame: i32) -> Lifetime {
        match self.lifetime {
            Lifetime::Single(_) => Lifetime::Single(frame),
            l => l,
        }
    }
}

/// Size steps for [ and ]: fine for small sizes, coarse for large ones.
fn brush_step(size: f32) -> f32 {
    match size {
        s if s < 10.0 => 1.0,
        s if s < 50.0 => 5.0,
        s if s < 100.0 => 10.0,
        s if s < 200.0 => 25.0,
        s if s < 300.0 => 50.0,
        s if s < 1000.0 => 100.0,
        _ => 250.0,
    }
}

struct App {
    /// Editing the shapes of the selected Roto node.
    roto: roto_ui::RotoEdit,
    /// Color picker: (target field, pixel) to sample after the image is computed.
    pipette_pick: Option<(u8, [u32; 4])>,
    /// Picker: start of the rectangle dragged in the image (area average).
    pipette_drag: Option<egui::Pos2>,
    /// Last position taken by the picker during a Ctrl + drag (avoids re-sampling the same pixel).
    pipette_last: Option<egui::Pos2>,
    /// The node selected when the picker was armed (its panel's colour): another node selected
    /// switches the picker off.
    pipette_owner: Option<Option<usize>>,
    /// Info bar: pixel read (node, x, y), its value, time of the read.
    pix_at: Option<(usize, u32, u32)>,
    pix_val: Option<[f32; 4]>,
    pix_t: f64,
    /// Timeline (sequences): transport, range, preloading, range render in progress.
    timeline: timeline::Timeline,
    tl_range: Option<(i32, i32)>,
    /// The graph reads a sequence (otherwise the timeline runs on 1-100).
    has_seq: bool,
    prefetch_tx: std::sync::mpsc::Sender<PrefetchPlan>,
    prefetch_at: Option<(i32, i8, u64)>,
    /// Range render: (Write, next frame, last frame, frame to restore).
    /// Render in progress (progress bar in place of the UI).
    render_run: Option<RenderRun>,
    /// Requested frame not yet decoded: the display keeps the previous frame meanwhile.
    tl_pending: Option<i32>,
    /// Editing the gradient of the selected Ramp node.
    ramp: ramp_ui::RampEdit,
    vignette: vignette_ui::VignetteEdit,
    geo: geo_ui::GeoEdit,
    gridwarp: gridwarp_ui::GridWarpEdit,
    cornerpin: cornerpin_ui::CornerPinEdit,
    planar: planar_ui::PlanarEdit,
    /// CameraTracker: selection and settings of its panel, the solve running in the background
    /// (node, its result).
    camtrack: camtrack_ui::CamTrackEdit,
    /// The camera solve running: its node, its result to come, and its progress (None: a Refine).
    cam_solve: Option<(
        tracker_ui::RunTarget,
        std::sync::mpsc::Receiver<Result<Box<adam_engine::CameraTrackerParams>, String>>,
        Option<std::sync::Arc<adam_engine::camtrack::SolveProgress>>,
    )>,
    geo3d: geo3d_ui::Geo3dEdit,
    /// 3D view of the viewer (Tab over the viewer), None in 2D.
    /// The graphics card: errors reported, a lost device's emergency copy and restart.
    gpu: gpu_lost::GpuWatch,
    view3d: Option<geo3d_ui::View3d>,
    /// Last 3D view, found again on the next Tab.
    view3d_keep: geo3d_ui::View3d,
    tracker: tracker_ui::TrackerEdit,
    /// Measure: the panel's range choice and the viewer handle being dragged.
    measure: measure_ui::MeasureEdit,
    /// The trackers' learned guide: the loaded model, its download.
    track_guide: track_guide::Guides,
    /// Matte nodes: the model working in the background, their clicks in the viewer.
    matte: matte_ui::MatteUi,
    aicrypto: aicrypto_ui::AiCryptoUi,
    /// Tracking in progress (Tracker node), one frame per update.
    track_run: Option<tracker_ui::TrackRunUi>,
    /// Rig A / B of the selected Flare node.
    flare: flare_ui::FlareEdit,
    /// Global undo: graph snapshots (RON text).
    undo: Vec<String>,
    redo: Vec<String>,
    snapshot: String,
    /// The Read panel's path field, and the node whose field has the keyboard (None: the
    /// field follows the node's path).
    read_path_edit: String,
    read_path_edit_for: Option<usize>,
    viewer_rect: Option<egui::Rect>,
    /// Dockable windows (tabs), their last saved layout.
    dock: egui_dock::DockState<Tab>,
    dock_saved: String,
    dock_check_at: f64,
    /// Windows moved out into their own Windows window (2nd screen), and the one to move out.
    detached: Vec<Detached>,
    detached_rects: Vec<(Tab, [f32; 4])>,
    /// A detached window dragged by its grip: which, and where the pointer holds it (from its
    /// outer corner); dropped on a panel of the main window, it goes back there.
    snap_grab: Option<(Tab, egui::Vec2)>,
    /// A detached window moved by its system title bar (Windows): which one, and each window's
    /// last position, to tell such a move from a placement.
    title_drag: Option<Tab>,
    title_last: Vec<(Tab, egui::Rect)>,
    /// The main window's handle (Windows), and the detached windows already given to it as
    /// their owner: they stay above it and come back with it, as a palette does.
    main_hwnd: isize,
    owned: Vec<(Tab, isize)>,
    /// Detached windows to (re)place over Gear Comp and bring to front.
    gather_windows: Vec<Tab>,
    detach_request: Option<Tab>,
    /// The layout to come back to while one window is maximised (card button).
    max_restore: Option<egui_dock::DockState<Tab>>,
    /// The right column of a default layout to bring to its Gear width once laid out.
    column_fit: bool,
    /// A single image: the timeline's card taken out of the layout; where it goes back (the
    /// node that held it with its neighbour, and whether it was below).
    timeline_hidden: Option<(usize, bool)>,
    /// Window to put into a slot (+ button, right-click on the tab bar).
    dock_add: Option<(egui_dock::NodePath, Tab)>,
    /// `dock_add` asked in a detached window (its key): the panel goes into that window's group.
    dock_add_in: Option<Tab>,
    /// The place a window dragged over a detached window will take there (its key, the place
    /// in its points), lit in that window.
    snap_hint: Option<(Tab, egui::Rect)>,
    /// Right-click in the empty part of a tab bar: (slot, menu position).
    bar_menu: Option<(egui_dock::NodePath, egui::Pos2)>,
    /// Windows present in the dock (read before it is shown, during which it is taken out).
    open_tabs: Vec<Tab>,
    /// Current workspace, the user's ones, name being typed.
    workspace: String,
    user_workspaces: Vec<Workspace>,
    ws_dialog: Option<String>,
    /// Workspace actions requested during the frame (applied after the tabs).
    ws_actions: Vec<WsAction>,
    /// Mask node tool: 0 magic wand, 1 pen, 2 brush, 3 rectangle, 4 ellipse, 5 lasso (M,
    /// Shift+M: the next one).
    mask_tool: u8,
    /// Selection being drawn (rectangle, ellipse, lasso): its points (image pixels) and how it
    /// combines (0 new, 1 add, 2 remove).
    marquee: Option<(Vec<[f32; 2]>, u8)>,
    /// Review annotations on the viewer image.
    annot: annot_ui::AnnotEdit,
    /// Curve editor (Animation tab).
    curves: curves_ui::CurveEditor,
    /// The Dope Sheet (Alt+D): keys of every animated node over a frame ruler, Read bars.
    dopesheet: dopesheet::DopeSheet,
    /// Scene opening in progress (loading screen).
    opening: Option<opening::OpenJob>,
    /// Sources already seen: a new one (loaded file) goes through the loading screen.
    known_sources: usize,
    /// Displayed node the cache was last fitted to (`start_caching`).
    cache_viewed: Option<usize>,
    /// Displayed node whose image was computed at least once, and whether the last
    /// computation was long: a new node is then announced ("Computing" badge) before its
    /// first computation, which freezes the interface.
    computed_view: Option<usize>,
    slow_view: bool,
    computing_badge: bool,
    /// A heavy view, computed a slice an image of the window (fine_view.rs).
    fine: fine_view::FineView,
    /// Caching about to start: sources to decode and frames spent waiting for the capture of
    /// the interface (shown behind the "Caching" card).
    caching_wait: Option<(Vec<usize>, u32)>,
    /// Adam Corpo: shared session.
    #[cfg(feature = "corpo")]
    corpo: corpo::Corpo,
    /// Ramp_P: dragged marker (0 start, 1 end).
    rampp_drag: Option<u8>,
    engine: Engine,
    brush: Brush,
    /// Cryptomatte eyedropper switched on from its panel: a plain click in the viewer picks.
    crypto_pick: bool,
    /// Pick just switched on: the Cryptomatte goes into the viewer (once), so the picks show.
    crypto_pick_show: bool,
    recompose_request: Option<usize>,
    /// Reads whose EXR carries a camera (their "Create Camera from metadata" button), by resolved
    /// path: one header read per path, not per paint.
    exr_cam_reads: std::collections::HashMap<String, bool>,
    /// The Assistant tab (language model working through the agent tools).
    assistant: assistant::Assistant,
    /// The Add-ons window (Add-ons > Manage add-ons…).
    addons_ui: addons_ui::AddonsUi,
    /// Panels of add-ons (addon_panels.rs).
    addon_panels: addon_panels::AddonPanels,
    addons_menu: addons_menu::AddonsMenu,
    /// Python scripting: the script host, the Script Editor, the Scripts menu, script panels.
    scripts: script_host::Scripts,
    /// Assistant guide: step last handled (selection, setting to scroll to), frames left to scroll.
    guide_seen: u64,
    guide_scroll: u8,
    /// Scene the assistant asked to open (opened like File > Open, saving asked first).
    agent_open: Option<PathBuf>,
    /// File of another software dropped or opened: converted, then opened (`import_scene`)
    import_req: Option<PathBuf>,
    /// Converted before: (file, scene next to it, saving already asked): open it or convert again?
    import_choice: Option<(PathBuf, PathBuf, bool)>,
    importing: Option<import_scene::Job>,
    /// Converted scene being opened (local copy) and the scene it is offered to be saved as
    import_open: Option<(PathBuf, PathBuf)>,
    /// Scene opened from a conversion, not saved yet: saved next to the converted file
    pub(crate) import_save_as: Option<PathBuf>,
    import_report: Option<import_scene::Converted>,
    thumbs: thumbs::Thumbs,
    render_request: Option<usize>,
    /// Writes to render in the background (empty: every enabled Write), handled at the next frame.
    bg_render_request: Option<Vec<usize>>,
    /// A render an agent asked for (`render` tool): the Write (None: every enabled Write) and
    /// whether in the background; `start_agent_render` asks `render_guard::agent_render_plan`
    /// again just before it starts.
    agent_render: Option<(Option<usize>, bool)>,
    /// Why the last render an agent asked for did not start (the files it would have replaced);
    /// `render status` tells it.
    render_refused: Option<String>,
    /// Renders running in their own `gear-comp` process (Renders panel).
    render_queue: render_queue::RenderQueue,
    /// Render > Send to farm…: a job for a render queue on shared storage (farm_ui.rs).
    farm: farm_ui::FarmDialog,
    /// Tile pool buffers lent to the background render running (`Engine::lend_pool`), taken
    /// back once no render runs.
    render_lent: usize,
    log_seen: usize,
    graph_ui: GraphUi,
    layer: String,
    view_x: f32,
    view_y: f32,
    scale: f32,
    exposure: f32,
    /// Viewer background around the image (index into VIEWER_BGS), remembered across sessions.
    viewer_bg: usize,
    channel: u32,
    display_mode: u32,
    ocio: Option<adam_ocio::OcioDisplay>,
    ocio_display: String,
    ocio_view: String,
    /// Histogram of the displayed image (at the top of the settings panel).
    histogram: histogram::Histogram,
    /// Reduced readback of the viewed image, shared by the histogram and the scopes.
    readback: histogram::Readback,
    scopes: scopes::Scopes,
    /// Viewer review tools: gamma, zebras / false colour, A/B compare.
    review: review::Review,
    score_mixer: Option<score_mixer::Mixer>,
    /// Compare versions (Read > Compare with…): A/B in the viewer.
    compare: compare::Compare,
    /// The scene's views in the viewer: the stereo display modes, the scene views window.
    stereo: stereo_ui::Stereo,
    /// Render region of the viewer: the only part of the image computed while it is on.
    region: region::Region,
    /// The viewer's last whole image (node, level, tiles, their slots), and the one kept around the
    /// render region while it is on (shown as it was, nothing computed there).
    last_full: Option<RegionImage>,
    region_frozen: Option<RegionImage>,
    lut_dirty: bool,
    lut_pending: Option<Arc<Vec<u16>>>,
    /// Scene file (None: not saved yet).
    graph_path: Option<PathBuf>,
    /// When the gizmos' and LiveGroups' files were last checked (groups_ui.rs).
    groups_checked: f64,
    /// Snapshot at the last save (title "*" if the scene has changed since).
    saved_snapshot: String,
    prefs: prefs::Prefs,
    /// Startup in progress (splash screen and staged loading).
    boot: Option<splash::Boot>,
    /// Frames left before the main window is shown, after the opening (hidden meanwhile).
    #[cfg_attr(not(windows), allow(dead_code))]
    reveal_in: u32,
    /// Read whose file changed on disk (new render); last check.
    changed_reads: std::collections::HashSet<usize>,
    /// Write nodes' output folders: resolved path, when it was looked up, what is wrong with it;
    /// looked up again when the path changes or after a while (`refresh_write_issues`).
    write_folders: std::collections::HashMap<usize, (String, Instant, Vec<adam_engine::Issue>)>,
    /// DataMask / Ramp_P: data input seen on the previous frame (connection changed →
    /// layer taken from the connected Shuffle).
    data_inputs: std::collections::HashMap<usize, Option<usize>>,
    /// Backup of the scene a few seconds after each change (backup.rs), and the backups a
    /// previous session left behind, to restore or discard.
    backup: backup::Timer,
    backup_offers: Vec<backup::Offer>,
    /// A cache folder that cannot be written: the message and when to show it (a few seconds
    /// after the window is up, once the opening messages are past).
    cache_note: Option<(f64, String)>,
    /// The viewer would like full resolution for the displayed sequence frame (zoom ≥ 100 %, stopped).
    want_full: bool,
    reload_check_at: f64,
    /// The disk being asked on a thread of its own whether Reads changed (`read_changes_poll`):
    /// the scene asked for and the Reads found changed (uid, what was compared), and when it was
    /// asked.
    reload_probe: Option<(std::sync::mpsc::Receiver<(u64, Vec<(u64, adam_engine::ReadDiskProbe)>)>, f64)>,
    /// Held by each of those threads while it runs: one given up on (a share that does not
    /// answer) is not followed by more than one other.
    reload_threads: std::sync::Arc<()>,
    /// GearCaustics bake / analysis in progress (subprocess).
    caus_runner: caustics_bake::Runner,
    /// Last message shown and its instant (bubble on the image).
    msg_seen: String,
    msg_at: f64,
    dialogs: menus::Dialogs,
    /// Beta testing: GitHub sign-in, reports, update notice.
    beta: beta::Beta,
    message: String,
    fit_pending: bool,
    /// The viewer showed an image last frame: the first image after none (a Read dropped in an
    /// empty scene…) is fitted, not shown at 100 %.
    had_image: bool,
    /// The viewer's zoom lock (Alt+Z) and the zoom asked from the View menu (bookmarks.rs).
    viewer_zoom: bookmarks::ViewerZoom,
    backend: String,
    adapter: String,
    frame_ms: f32,
    eval_ms: f32,
    last_level: u32,
    /// Last RAM monitoring (s).
    ram_check_t: f64,
    /// Viewer proxy: image computed at least at this level (0 none, 1 = 1/2, 2 = 1/4, 3 = 1/8);
    /// export stays at full resolution. `proxy_last`: the one Ctrl+P turns back on.
    proxy: u32,
    proxy_last: u32,
    /// Auto playback: chosen level (1 to 3) and last frame-rate check.
    play_auto: u32,
    play_auto_check: f64,
    play_was: bool,
    /// Last working resolution (playback / proxy): on each change, the cache of the
    /// other resolutions is cleared (otherwise they add up in memory).
    work_level: u32,
    /// Last user action (s): cache filling while paused waits for 1 s of calm.
    last_touch: f64,
    /// Last time the interface had work to show (viewer tiles computed or uploaded, playback,
    /// a render, a loading or caching screen): until 2 s after it and after the last input, the
    /// window refreshes at full rate; then slowly, so that an idle window costs almost nothing.
    last_busy: f64,
    /// The viewer computed or uploaded tiles during this frame.
    viewer_worked: bool,
    last_tiles: usize,
    /// The last image shown (tile table and parameters): shown again while another node's
    /// first image is waiting (Computing badge, Caching screen) rather than a black viewer.
    last_shown: Option<(Vec<u32>, gpu::Params)>,
    /// Where the viewer drew it (its window's points), to draw it again while it cannot compute.
    last_viewer_rect: Option<egui::Rect>,
    /// Shortcuts typed in a detached window (Ctrl+S, Ctrl+O…): replayed in the main
    /// window on the next frame, where they are handled. `forward_mods`: modifiers to
    /// reset after the replay.
    forward_keys: Vec<(egui::Key, egui::Modifiers)>,
    forward_mods: bool,
    /// The other viewers, the viewers' pause, the broadcast monitor (viewers.rs).
    viewers: viewers::ViewersUi,
    /// The properties panels kept open and the floating ones (panels.rs); the floating one to
    /// bring to the front.
    panels: panels::Panels,
    panels_front: Option<u64>,
    /// The flipbooks and their players (flipbook.rs).
    flipbooks: flipbook::Flipbooks,
    /// The other open scenes (tabs), and the keys and gestures that go with them (scene_tabs.rs).
    scenes: scene_tabs::SceneTabs,
    /// "Close other scenes" under way: the tab kept, and the one whose save question is open.
    close_others: Option<(u32, Option<u32>)>,
    /// The 2D viewer's display tools: matte overlay, bars, overlays, input process, pixel
    /// aspect, sampled region (viewer2d.rs).
    v2d: viewer2d::ViewerTools,
    /// --play and --capture, acted on once the window is up (capture.rs).
    launch: capture::Live,
}

impl App {
    fn bake_lut(&mut self) {
        self.lut_dirty = false;
        let Some(o) = &self.ocio else { return };
        let t0 = Instant::now();
        match o.bake(&self.ocio_display, &self.ocio_view, LUT_SIZE) {
            Ok(lut) => {
                // the AI models look at the frames as the viewer shows them (an ACES view)
                adam_matte::image::set_view(
                    adam_engine::display_referred_space(&self.ocio_display, &self.ocio_view)
                        .and_then(|_| adam_matte::image::ViewLut::new(lut.size as usize, &lut.data, adam_ocio::SHAPER_LO, adam_ocio::SHAPER_HI)),
                );
                let half: Vec<u16> = lut.data.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
                self.lut_pending = Some(Arc::new(half));
                self.message = fill(
                    t("OCIO {} / {}: LUT {}x{}x{} computed in {} ms"),
                    &[&self.ocio_display, &self.ocio_view, &LUT_SIZE, &LUT_SIZE, &LUT_SIZE, &format!("{:.0}", t0.elapsed().as_secs_f64() * 1000.0)],
                );
            }
            Err(e) => self.message = fill(t("OCIO error: {}"), &[&e]),
        }
    }

    /// Every new status-bar message goes to the session log (called where the status bar sees
    /// it change, whoever set it).
    fn log_status(&self) {
        if !self.message.trim().is_empty() {
            adam_core::session_log::line("status", &self.message);
        }
    }

    /// The RAWs being demosaiced on their own threads: a small card over the bottom of the viewer
    /// (the loading card's look: one line and a thin bar), the window live meanwhile.
    fn raw_jobs_card(&self, ctx: &egui::Context) {
        let jobs = self.engine.raw_jobs();
        let Some((name, done, step)) = jobs.first() else { return };
        ctx.request_repaint_after(std::time::Duration::from_millis(100));
        let Some(r) = self.viewer_rect else { return };
        let w = 360.0f32.min(r.width() - 20.0).max(120.0);
        let line = if jobs.len() > 1 {
            fill(t("Demosaicing {} ({} files) · {}"), &[name, &jobs.len(), &t(step)])
        } else {
            fill(t("Demosaicing {} · {}"), &[name, &t(step)])
        };
        egui::Area::new(egui::Id::new("raw-jobs-card"))
            .order(egui::Order::Foreground)
            .interactable(false)
            .fixed_pos(egui::pos2(r.center().x - w * 0.5, r.bottom() - 64.0))
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.set_width(w);
                    ui.add(egui::Label::new(line).truncate());
                    ui.add(egui::ProgressBar::new(*done).desired_width(w).desired_height(6.0).fill(crate::theme::accent()));
                });
            });
    }

    /// Picker: color of the displayed image (node `viewed`) at pixel (x, y) → field of the selected
    /// node. A hue keeps its tint (maximum brought to 1); a color stays as is.
    /// Render in progress: one step per UI frame (preparation, tile batches,
    /// writing), with progress, step and time left; Esc or Cancel stops it.
    fn render_frame(&mut self, root: &mut egui::Ui) {
        let ctx = root.ctx().clone();
        ctx.request_repaint();
        let Some(mut run) = self.render_run.take() else { return };
        let n_frames = (run.last - run.first + 1).max(1);
        // share of the current frame: preparation 5 %, tiles 90 %, writing 5 %
        let (done, total) = run.task.as_ref().map(|t| t.progress()).unwrap_or((0, 1));
        let prepared = run.task.as_ref().is_some_and(|t| t.prepared());
        let part = if run.writing { 0.95 } else if prepared { 0.05 + 0.9 * done as f32 / total.max(1) as f32 } else { 0.0 };
        let overall = ((run.cur - run.first) as f32 + part) / n_frames as f32;
        let elapsed = run.t0.elapsed().as_secs_f32();
        let video = run.task.as_ref().is_some_and(|t| t.is_video());
        let step = if run.writing && video {
            t("Encoding the frame into the video…").to_string()
        } else if run.writing {
            t("Writing the file…").to_string()
        } else if !prepared {
            t("Preparing (full-resolution Glow / Flare)…").to_string()
        } else {
            fill(t("Computing tiles {} / {}"), &[&done, &total])
        };
        let mut cancel = ctx.input(|i| i.key_pressed(egui::Key::Escape));
        publish_render_status(&mut run, overall, n_frames, elapsed);
        egui::CentralPanel::default().show(root, |ui| {
            let r = ui.max_rect();
            let w = (r.width() * 0.45).clamp(340.0, 640.0);
            let card = egui::Rect::from_center_size(r.center(), egui::vec2(w, 200.0));
            ui.scope_builder(egui::UiBuilder::new().max_rect(card), |ui| {
                ui.vertical_centered(|ui| {
                    ui.heading(fill(t("Rendering {}"), &[&run.name]));
                    if !run.path.is_empty() {
                        ui.weak(&run.path);
                    }
                    ui.add_space(10.0);
                    let txt = if run.seq { fill(t("frame {} ({} / {})"), &[&run.cur, &(run.cur - run.first + 1), &n_frames]) } else { String::new() };
                    ui.add(egui::ProgressBar::new(overall.clamp(0.0, 1.0)).desired_width(w).show_percentage().text(txt));
                    ui.add_space(6.0);
                    ui.label(&step);
                    let remain = if overall > 0.02 { elapsed / overall * (1.0 - overall) } else { f32::NAN };
                    let mmss = |sec: f32| format!("{}:{:02}", (sec / 60.0) as u32, (sec % 60.0) as u32);
                    ui.weak(if remain.is_finite() {
                        fill(t("elapsed {} · remaining about {}"), &[&mmss(elapsed), &mmss(remain)])
                    } else {
                        fill(t("elapsed {}"), &[&mmss(elapsed)])
                    });
                    if !run.last_stats.is_empty() {
                        ui.weak(&run.last_stats);
                    }
                    if run.skipped > 0 {
                        ui.weak(fill(t("{} frame(s) already on disk, skipped"), &[&run.skipped]));
                    }
                    ui.add_space(8.0);
                    if crate::guide_ui::button(ui, "Cancel (Esc)").clicked() {
                        cancel = true;
                    }
                });
            });
        });
        let end = |app: &mut Self, run: &RenderRun, ok: bool, msg: String| {
            app.scripts.emit("render_finished", serde_json::json!({"write": run.name, "ok": ok, "frame": run.cur, "message": msg}));
            clear_render_status();
            if run.seq {
                app.engine.set_frame(run.back);
            }
            app.engine.exact = false;
            app.engine.unpin_all();
            adam_core::session_log::line("render", &format!("{} ended after {:.1} s, frame {} ({}): {msg}", run.name, run.t0.elapsed().as_secs_f64(), run.cur, run.path));
            app.message = msg;
        };
        if cancel {
            end(self, &run, false, fill(t("Render cancelled at frame {}"), &[&run.cur]));
            return;
        }
        // one step
        if run.task.is_none() {
            // the frames already on disk are left as they are when the Write asks for it, all
            // those in a row within this one step (a clip: as a whole, so not while one is being written)
            if run.skip_existing && !run.sink.is_open() {
                if let Ok(tpl) = adam_render::write_output_template(&self.engine, run.id) {
                    let on_disk = |f: i32| {
                        let p = adam_render::resolve_path(&tpl, f);
                        std::fs::metadata(&p).is_ok_and(|m| m.len() > 0).then_some(p)
                    };
                    while let Some(p) = on_disk(run.cur) {
                        run.skipped += 1;
                        run.path = p.to_string_lossy().to_string();
                        if run.cur >= run.last {
                            let msg = if run.skipped >= n_frames as usize {
                                fill(t("Render: every frame of {} was already on disk ({} skipped)"), &[&run.name, &run.skipped])
                            } else {
                                fill(t("Render finished: frames up to {} ({} already on disk, skipped)"), &[&run.last, &run.skipped])
                            };
                            end(self, &run, true, msg);
                            return;
                        }
                        run.cur += 1;
                    }
                }
            }
            if run.seq {
                self.engine.set_frame(run.cur);
            }
            match adam_render::RenderTask::new(&mut self.engine, run.id, run.cur) {
                Ok(task) => {
                    run.path = task.path().to_string();
                    run.task = Some(task);
                }
                Err(e) => {
                    end(self, &run, false, fill(t("Render failed: {}"), &[&e]));
                    return;
                }
            }
        } else if !run.task.as_ref().unwrap().eval_done() {
            if let Err(e) = run.task.as_mut().unwrap().step(&mut self.engine, Some(std::time::Duration::from_millis(40))) {
                end(self, &run, false, fill(t("Render failed at frame {}: {}"), &[&run.cur, &e]));
                return;
            }
        } else if !run.writing {
            // one frame to show "writing the file" before blocking on the write
            run.writing = true;
        } else {
            let cfg = self.ocio.as_ref().map(|o| o.path.clone());
            let task = run.task.take().unwrap();
            match task.finish_into(&mut self.engine, cfg.as_deref(), &mut run.sink) {
                Ok(st) => {
                    run.last_stats = st.to_string();
                    run.writing = false;
                    self.scripts.emit("render_frame_done", serde_json::json!({"write": run.name, "frame": run.cur, "path": st.path}));
                    if run.cur >= run.last {
                        // a video clip is closed and takes its name now
                        let finished = run.sink.finish();
                        let ok = finished.is_ok();
                        let mut msg = match finished {
                            Ok(Some(v)) => fill(t("Render finished: {} ({} frames, encoder {})"), &[&v.path.display(), &v.frames, &v.encoder]),
                            Ok(None) if run.seq => fill(t("Render finished: frames up to {} — {}"), &[&run.last, &st]),
                            Ok(None) => fill(t("Render: {}"), &[&st]),
                            Err(e) => fill(t("Render failed: {}"), &[&e]),
                        };
                        if run.skipped > 0 {
                            msg = format!("{msg} · {}", fill(t("{} frame(s) already on disk, skipped"), &[&run.skipped]));
                        }
                        end(self, &run, ok, msg);
                        return;
                    }
                    run.cur += 1;
                }
                Err(e) => {
                    end(self, &run, false, fill(t("Render failed at frame {}: {}"), &[&run.cur, &e]));
                    return;
                }
            }
        }
        self.render_run = Some(run);
    }

    /// Frames a render of Write `id` covers, as the farm renders it (`farm::write_range`): the
    /// Write's own range when it has one; else, for a sequence, the in / out points, or the range
    /// of what feeds this Write (not the timeline's, which follows the viewed node), or the
    /// animation's; else the current frame alone. The flag says whether the frames are numbered.
    fn render_range(&mut self, id: usize) -> (i32, i32, bool) {
        render_guard::render_range(&mut self.engine, id)
    }

    /// Background renders: the jobs that ended go to the status bar and the next one starts;
    /// the interface keeps refreshing while one runs (its progress comes from another thread).
    fn render_queue_tick(&mut self, ctx: &egui::Context) {
        use render_queue::Status;
        // before a render starts: room on the graphics card for it beside this window.
        // The window lends tile pool buffers (its tiles computed again when needed) and the
        // render's pool is sized to what is free; never both processes filling the card.
        let card = self.gpu.use_snapshot().filter(|s| s.total > 0).cloned();
        let (engine, lent) = (&mut self.engine, &mut self.render_lent);
        let prepare = || -> Result<Vec<String>, String> {
            let Some(card) = &card else { return Ok(Vec::new()) };
            let slice = engine.pool_slice_bytes();
            let (now, buffers) = engine.pool_lent();
            let lendable = buffers.saturating_sub(1).saturating_sub(now);
            let free = card.total.saturating_sub(card.used);
            match render_queue::plan_room(adam_render::DEFAULT_POOL_MB, free, card.total, slice, lendable) {
                Ok(room) => {
                    if room.lend > 0 {
                        let after = engine.lend_pool(now + room.lend);
                        *lent += after.saturating_sub(now);
                    }
                    adam_core::session_log::line(
                        "render",
                        &format!("background render: {} GB free on the card, {} GB of the tile pool lent, render pool {} MB", crate::gpu_use::gb(free), crate::gpu_use::gb(*lent as u64 * slice), room.pool_mb),
                    );
                    Ok(vec!["--pool".into(), room.pool_mb.to_string()])
                }
                Err(most) => Err(format!(
                    "not enough graphics card memory ({} GB could be freed, {} GB needed): close the programs using the card, or render in this window (Render menu)",
                    crate::gpu_use::gb(most),
                    crate::gpu_use::gb((render_queue::MIN_RENDER_POOL_MB << 20) + render_queue::RENDER_EXTRA)
                )),
            }
        };
        let ended = self.render_queue.tick(prepare);
        // no render runs any more: the window's tile pool taken back
        if self.render_lent > 0 && self.render_queue.running() == 0 {
            let (now, _) = self.engine.pool_lent();
            self.engine.lend_pool(now.saturating_sub(self.render_lent));
            adam_core::session_log::line("render", "background render over: tile pool taken back");
            self.render_lent = 0;
        }
        for e in ended {
            let p = &e.progress;
            if e.precache {
                // the frames it wrote are read from now on (nothing remembered as absent)
                self.engine.node_cache_forget();
                self.message = match p.status {
                    Status::Done => fill(t("Precache of {} finished: {} frame(s) computed, {} already cached"), &[&e.write, &p.rendered, &p.skipped]),
                    Status::Cancelled => fill(t("Precache of {} cancelled after {} frame(s)"), &[&e.write, &p.rendered]),
                    _ => fill(t("Precache of {} failed: {}"), &[&e.write, &crate::i18n::t_dyn(&p.last_error)]),
                };
                continue;
            }
            self.message = match p.status {
                Status::Done if p.skipped > 0 => fill(
                    t("Background render of {} finished: {} frame(s) written, {} already on disk → {}"),
                    &[&e.write, &p.rendered, &p.skipped, &e.output],
                ),
                Status::Done => fill(t("Background render of {} finished: {} frame(s) → {}"), &[&e.write, &p.rendered, &e.output]),
                Status::Cancelled => fill(t("Background render of {} cancelled after {} frame(s)"), &[&e.write, &p.rendered]),
                _ => fill(t("Background render of {} failed: {}"), &[&e.write, &crate::i18n::t_dyn(&p.last_error)]),
            };
        }
        if self.render_queue.running() > 0 {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
    }

    /// What DiskCache node `id`'s panel shows: the frames Precache fills (the in / out points,
    /// else the range of what feeds it, else the timeline's, else the current frame), how many of
    /// them are on disk, its Precache job.
    fn disk_cache_context(&mut self, id: usize) -> crate::disk_cache_ui::Ctx {
        let f = self.engine.graph.frame;
        let range = self.engine.graph.in_out.or_else(|| self.engine.frame_range_of(id)).or(self.tl_range).unwrap_or((f, f));
        let name = self.engine.graph.get(id).map(|n| n.name.clone()).unwrap_or_default();
        let job = self.render_queue.precache_job(&name).map(|(_, p, frames, started)| {
            let done = (p.rendered + p.skipped) as f32 / frames.max(1) as f32;
            (done.max(p.percent as f32 / 100.0), p.rendered, p.skipped, started)
        });
        crate::disk_cache_ui::Ctx {
            range,
            status: self.engine.node_cache_status(id, range),
            job,
            connected: self.engine.graph.get(id).is_some_and(|n| n.inputs.first().copied().flatten().is_some()),
            folder: adam_engine::node_cache::dir().map(|d| d.to_string_lossy().replace('\\', "/")),
        }
    }

    /// What DiskCache node `id`'s panel asked for.
    fn disk_cache_command(&mut self, id: usize, c: crate::disk_cache_ui::Cmd, range: (i32, i32)) {
        let name = self.engine.graph.get(id).map(|n| n.name.clone()).unwrap_or_default();
        match c {
            crate::disk_cache_ui::Cmd::Precache => self.start_precache(id, range),
            crate::disk_cache_ui::Cmd::Cancel => {
                if let Some((job, ..)) = self.render_queue.precache_job(&name) {
                    self.render_queue.cancel(job);
                }
            }
            crate::disk_cache_ui::Cmd::Clear => {
                let freed = self.engine.node_cache_clear_node(id);
                self.message = fill(t("{}: its cached frames removed ({} GB)"), &[&name, &format!("{:.2}", freed as f64 / (1u64 << 30) as f64)]);
            }
        }
    }

    /// Precache of DiskCache node `id` over `range` in its own `gear-comp` process (the Renders
    /// panel shows it), on a copy of the scene beside it, as a background render.
    fn start_precache(&mut self, id: usize, range: (i32, i32)) {
        if self.graph_path.is_none() && !self.save_scene(false) {
            self.message = t("Precache: save the scene first (the render reads a copy beside it)").into();
            return;
        }
        let Some(scene) = self.graph_path.clone() else { return };
        let Some(dir) = adam_engine::node_cache::dir() else {
            self.message = t("The DiskCache folder is off: set one in Settings.").into();
            return;
        };
        let Some(name) = self.engine.graph.get(id).map(|n| n.name.clone()) else { return };
        if self.render_queue.precache_job(&name).is_some() {
            return;
        }
        self.engine.scene_name = scene.to_string_lossy().to_string();
        self.engine.resolve_reads();
        let copy = render_queue::copy_path(&scene, |p| p.exists());
        if let Err(e) = self.engine.graph.save(&copy) {
            self.message = fill(t("Background render: the scene copy could not be written: {}"), &[&e]);
            return;
        }
        let (first, last) = (range.0.min(range.1), range.0.max(range.1));
        let args = render_queue::precache_args(&copy, &scene, &name, first, last);
        self.render_queue.enqueue_precache(name.clone(), dir.to_string_lossy().replace('\\', "/"), first, last, copy, args);
        self.render_refused = None;
        self.message = fill(t("Precache of {} queued: frames {} to {} (Renders panel)"), &[&name, &first, &last]);
    }

    /// Renders Writes in their own `gear-comp` process (`ids`; none: every enabled Write). The
    /// scene needs a file (an untitled one is saved first): a copy of the graph goes beside it
    /// for each job, so relative footage paths still resolve. The Renders panel opens.
    fn start_background_renders(&mut self, ids: Vec<usize>) {
        let ids: Vec<usize> = if ids.is_empty() { render_guard::enabled_writes(&self.engine) } else { ids };
        if ids.is_empty() {
            self.message = t("Background render: no Write node in the scene").into();
            return;
        }
        if self.graph_path.is_none() && !self.save_scene(false) {
            self.message = t("Background render: save the scene first (the render reads a copy beside it)").into();
            return;
        }
        let Some(scene) = self.graph_path.clone() else { return };
        self.engine.scene_name = scene.to_string_lossy().to_string();
        // each Read keeps the path of its file, as when saving
        self.engine.resolve_reads();
        let mut queued = 0;
        for id in ids {
            let Some(node) = self.engine.graph.get(id) else { continue };
            let name = node.name.clone();
            let skip = adam_render::farm::skips_existing(&node.kind);
            let output = match adam_render::write_output_template(&self.engine, id) {
                Ok(o) => o,
                Err(e) => {
                    self.message = fill(t("{}: {}"), &[&name, &e]);
                    continue;
                }
            };
            let (first, last, _) = self.render_range(id);
            let copy = render_queue::copy_path(&scene, |p| p.exists());
            if let Err(e) = self.engine.graph.save(&copy) {
                self.message = fill(t("Background render: the scene copy could not be written: {}"), &[&e]);
                break;
            }
            let args = render_queue::job_args(&copy, &scene, &name, first, last, skip);
            self.render_queue.enqueue(name, output, first, last, copy, args);
            queued += 1;
        }
        if queued > 0 {
            self.render_refused = None;
            self.show_tab(Tab::Renders);
            self.message = fill(t("{} background render(s) queued: see the Renders panel"), &[&queued]);
        }
    }

    /// A Read node of Write `id`'s output beside it, not connected: the frames written so far
    /// (the sequence as the Write names it, a still, or the clip). Nothing is created while no
    /// frame is on disk.
    fn read_back_write(&mut self, id: usize) {
        let Ok(output) = adam_render::write_output_template(&self.engine, id) else { return };
        let on_disk =
            if adam_engine::seq::is_pattern(&output) { !adam_engine::seq::scan_frames(&output).is_empty() } else { Path::new(&output).is_file() };
        if !on_disk {
            self.message = fill(t("Nothing to read back yet: no frame of {} on disk"), &[&output]);
            return;
        }
        let Some((pos, write_name)) = self.engine.graph.get(id).map(|n| (n.pos, n.name.clone())) else { return };
        // the frames may have been rendered again since the last look (more of them, or new
        // ones): the folder is read again, not the range found then
        if adam_engine::seq::is_pattern(&output) {
            self.engine.forget_sequence(&output);
        }
        match self.engine.read_file(Path::new(&output)) {
            Ok((src, keep)) => {
                // a name of its own (Read_Comp, Read_Comp2…), to the right of the Write
                let base = format!("Read_{write_name}");
                let taken = |s: &str| self.engine.graph.ids().any(|i| self.engine.graph.get(i).is_some_and(|n| n.name == s));
                let name = if taken(&base) { (2..).map(|k| format!("{base}{k}")).find(|s| !taken(s)).unwrap_or(base) } else { base };
                let rid = self.engine.graph.add(&name, NodeKind::read(src, keep.clone()), vec![], [pos[0] + 180.0, pos[1]]);
                self.graph_ui.selection.clear();
                self.graph_ui.selection.insert(rid);
                self.graph_ui.selected = Some(rid);
                self.message = fill(t("Read back: {}"), &[&keep]);
            }
            Err(e) => self.message = fill(t("{}: {}"), &[&output, &e]),
        }
    }

    /// A render an agent asked for, at the moment it would start (after all of the agent's calls,
    /// `batch` included; called at the next frame, before `render_request` and
    /// `bg_render_request`): `render_guard::agent_render_plan` again, on the scene as it is now.
    /// Err: nothing starts, the status bar and `render status` (`render_refused`) say why.
    /// Ok(writes): exactly those Writes start, as the Render menu's (`render_request` in the
    /// window, else `start_background_renders`), and `render_refused` goes back to None. The
    /// window decides nothing itself; who wrote the Write's path does not matter. In the
    /// background an untitled scene is saved first (its dialog), as `start_background_renders`
    /// does: a relative Write path is then checked against the folder it renders into.
    fn start_agent_render(&mut self, id: Option<usize>, background: bool) {
        if background && self.graph_path.is_none() && !self.save_scene(false) {
            self.message = t("Background render: save the scene first (the render reads a copy beside it)").into();
            return;
        }
        match render_guard::agent_render_plan(&mut self.engine, id) {
            Err(why) => {
                self.message = t("The agent's render was refused: it would replace existing files").into();
                self.render_refused = Some(why);
            }
            Ok(writes) => {
                self.render_refused = None;
                match id {
                    Some(id) if !background => self.render_request = Some(id),
                    _ => self.bg_render_request = Some(writes),
                }
            }
        }
    }

    /// DataMask / Ramp_P reconnected to a Shuffle (through Dots): it reads that
    /// Shuffle's layer (P, N, shadow…). Only when the connection changes (not when opening a
    /// scene); the layer stays adjustable by hand afterwards.
    fn follow_data_inputs(&mut self) {
        let ids: Vec<usize> = self.engine.graph.ids().collect();
        for id in ids {
            let Some(n) = self.engine.graph.get(id) else { continue };
            if !matches!(n.kind, NodeKind::DataMask(_) | NodeKind::RampP(_)) {
                continue;
            }
            let inp = n.inputs.first().copied().flatten();
            let prev = self.data_inputs.insert(id, inp);
            if prev.is_none() || prev == Some(inp) {
                continue;
            }
            let Some(layer) = inp.and_then(|i| self.engine.graph.shuffled_layer(i)) else { continue };
            let name = n.name.clone();
            match self.engine.graph.get_mut(id).map(|n| &mut n.kind) {
                Some(NodeKind::DataMask(dm)) if dm.layer != layer => dm.layer = layer.clone(),
                Some(NodeKind::RampP(rp)) if rp.layer != layer => rp.layer = layer.clone(),
                _ => continue,
            }
            self.message = fill(t("{}: reads the {} pass of the connected Shuffle"), &[&name, &layer]);
        }
    }

    /// Team base tree (Alt+A, Node menu): under the selected Read, or the last Read.
    fn request_recompose(&mut self) {
        let is_read = |id: usize| matches!(self.engine.graph.get(id).map(|n| &n.kind), Some(NodeKind::Read { .. }));
        let target = self.graph_ui.selected.filter(|&s| is_read(s)).or_else(|| self.engine.graph.ids().filter(|&i| is_read(i)).last());
        match target {
            Some(r) => self.recompose_request = Some(r),
            None => self.message = t("Alt+A: no Read in the graph (drop an EXR)").into(),
        }
    }

    fn apply_pipette(&mut self, ctx: &egui::Context, field: u8, viewed: usize, r: [u32; 4]) {
        let (x, y) = (r[0], r[1]);
        // ChromaKeyer: color of the node's source (not the result), area average
        // (5 × 5 pixels for a single click)
        let ck_src = (PIP_CK_SCREEN..=PIP_CK_DBIAS).contains(&field)
            .then(|| self.graph_ui.selected.and_then(|s| self.engine.graph.passthrough(s)))
            .flatten();
        let c = match ck_src {
            Some(src) => {
                let r = if r[0] == r[2] && r[1] == r[3] { [r[0].saturating_sub(2), r[1].saturating_sub(2), r[0] + 2, r[1] + 2] } else { r };
                self.engine.sample_node_rect(src, r)
            }
            None if r[0] != r[2] || r[1] != r[3] => self.engine.sample_node_rect(viewed, r),
            None => self.engine.sample_node(viewed, x, y),
        };
        let Some(c) = c else {
            self.message = t("Eyedropper: outside the image").into();
            return;
        };
        let rgb = [c[0].max(0.0), c[1].max(0.0), c[2].max(0.0)];
        let mx = rgb[0].max(rgb[1]).max(rgb[2]);
        let tint = if mx > 1e-6 { rgb.map(|v| v / mx) } else { [1.0, 1.0, 1.0] };
        let msg = fill(t("Eyedropper: {}, {}, {} (pixel {}, {})"), &[&format!("{:.3}", rgb[0]), &format!("{:.3}", rgb[1]), &format!("{:.3}", rgb[2]), &x, &y]);
        if field == crate::color_picker::PIP_ANY {
            if crate::color_picker::deliver_pick(ctx, rgb) {
                self.message = msg;
            }
            return;
        }
        let Some(sel) = self.graph_ui.selected else {
            return;
        };
        let Some(node) = self.engine.graph.get_mut(sel) else {
            return;
        };
        match (&mut node.kind, field) {
            (NodeKind::Glow(gp), PIP_GLOW_TINT) => gp.tint = tint,
            (NodeKind::Flare(fp), PIP_FLARE_TINT) => fp.tint = tint,
            (NodeKind::Flare(fp), PIP_FLARE_HALO) => fp.halo_tint = tint,
            (NodeKind::Flare(fp), PIP_FLARE_STREAK) => fp.streak_tint = tint,
            (NodeKind::Flare(fp), PIP_FLARE_VEIL) => fp.veil_tint = tint,
            (NodeKind::Ramp(rp), PIP_RAMP0) => rp.color0 = [rgb[0], rgb[1], rgb[2], rp.color0[3]],
            (NodeKind::Ramp(rp), PIP_RAMP1) => rp.color1 = [rgb[0], rgb[1], rgb[2], rp.color1[3]],
            (NodeKind::Caustics(cp), f) if (PIP_CAUS_TINT0..PIP_CAUS_TINT0 + 4).contains(&f) => cp.tint[(f - PIP_CAUS_TINT0) as usize] = tint,
            (NodeKind::Caustics(cp), PIP_CAUS_ALBEDO) => cp.albedo_color = rgb,
            (_, PIP_PAINT) => self.brush.color = rgb,
            (NodeKind::ChromaKeyer(cp), PIP_CK_SCREEN) => cp.screen = rgb,
            (NodeKind::ChromaKeyer(cp), PIP_CK_ABIAS) => cp.alpha_bias = rgb,
            (NodeKind::ChromaKeyer(cp), PIP_CK_DBIAS) => {
                cp.despill_bias = rgb;
                cp.override_despill = true;
            }
            (NodeKind::ChromaKeyer(cp), PIP_CK_REPLACE) => cp.replace_color = rgb,
            _ => return,
        }
        self.message = msg;
    }

    /// Go to frame `f`: immediately if it is decoded, otherwise as soon as preloading has
    /// delivered it (the displayed frame stays meanwhile).
    /// Playback level: forced, or automatic (½ at start; ¼ then ⅛ if the actual
    /// frame rate stays below 80 % of the clip's for one second).
    fn play_level_now(&self) -> u32 {
        // a capture shows each frame complete: never at a playback level
        if self.capturing() {
            return 0;
        }
        let play = if self.prefs.play_level >= 0 { self.prefs.play_level as u32 } else { self.play_auto };
        // the proxy, when on, also imposes its level on frame preparation (otherwise they
        // decode at playback level and the proxy gains nothing)
        play.max(if self.prefs.proxy_enabled { self.proxy } else { 0 })
    }

    fn play_auto_update(&mut self, now: f64) {
        let playing = self.timeline.playing != 0;
        if playing && !self.play_was {
            self.play_auto = 1;
            self.play_auto_check = now + 1.5;
        }
        self.play_was = playing;
        if !playing || self.prefs.play_level >= 0 || now < self.play_auto_check {
            return;
        }
        self.play_auto_check = now + 1.0;
        // (the rate unset is 25, as everywhere: `max(1.0)` made the target 1 fps, never lowered)
        let target = self.engine.graph.fps_or_default();
        let real = self.timeline.measured_fps();
        if real > 0.0 && real < target * 0.8 && self.play_auto < 3 {
            self.play_auto += 1;
            self.play_auto_check = now + 1.5;
        }
    }

    /// Tracker buttons: starts or stops a tracking run.
    fn track_command(&mut self, node: usize, c: tracker_ui::TrackCmd) {
        match c {
            tracker_ui::TrackCmd::Stop => self.track_run = None,
            tracker_ui::TrackCmd::Export { cornerpin, stabilize } => {
                let Some(n) = self.engine.graph.get(node) else { return };
                let pos = [n.pos[0] + 180.0, n.pos[1]];
                let tp = match &n.kind {
                    NodeKind::Tracker(tp) => tp,
                    NodeKind::PlanarTracker(pp) => {
                        let Some((cp, keys)) = pp.bake_cornerpin(stabilize) else {
                            self.message = t("Nothing tracked to export").to_string();
                            return;
                        };
                        self.add_baked(NodeKind::CornerPin(Box::new(cp)), keys, pos);
                        return;
                    }
                    _ => return,
                };
                let baked = if cornerpin {
                    tp.bake_cornerpin(stabilize).map(|(cp, k)| (NodeKind::CornerPin(Box::new(cp)), k))
                } else {
                    tp.bake_transform(if stabilize { "stabilize" } else { "matchmove" }).map(|(tr, k)| (NodeKind::Transform(Box::new(tr)), k))
                };
                let Some((kind, keys)) = baked else {
                    self.message = if cornerpin { t("CornerPin export needs four enabled tracks with a position at the reference frame.") } else { t("No tracked track to export.") }.to_string();
                    return;
                };
                self.add_baked(kind, keys, pos);
            }
            tracker_ui::TrackCmd::Run { dir, single } => {
                let Some(range) = self.tl_range else {
                    self.message = t("Tracking needs a sequence or a video").to_string();
                    return;
                };
                let frame = self.engine.graph.frame;
                let limit = if dir > 0 { range.1 } else { range.0 };
                if frame == limit {
                    return;
                }
                let guide_name = match self.engine.graph.get(node).map(|n| &n.kind) {
                    Some(NodeKind::Tracker(tp)) => tp.guide.clone(),
                    Some(NodeKind::PlanarTracker(pp)) => pp.guide.clone(),
                    _ => String::new(),
                };
                let guide = match self.track_guide.guide(&guide_name) {
                    Ok(g) => g,
                    Err(why) => {
                        self.message = fill(t("{} Tracking by correlation only."), &[&why]);
                        None
                    }
                };
                let run: Option<Box<dyn adam_engine::tracker::StepRun>> = match self.engine.graph.get(node).map(|n| &n.kind) {
                    Some(NodeKind::Tracker(tp)) => {
                        let which = self.tracker.chosen(tp);
                        if which.is_empty() {
                            return;
                        }
                        // a track sized past what the tracker takes is left out: said when none is left
                        let too_large = which.iter().find_map(|&i| tp.tracks.get(i).and_then(|tr| tr.size_problem()));
                        match adam_engine::tracker::TrackRun::start(&mut self.engine, node, &which, frame, dir, guide) {
                            Some(r) => Some(Box::new(r)),
                            None => {
                                self.message = too_large.unwrap_or_else(|| t("No track to follow (a track needs a position at a frame)").to_string());
                                return;
                            }
                        }
                    }
                    Some(NodeKind::PlanarTracker(_)) => match adam_engine::planar::PlanarRun::start(&mut self.engine, node, frame, dir, guide) {
                        Some(r) => Some(Box::new(r)),
                        None => {
                            self.message = t("Nothing to track: the polygon needs three points or more, over textured pixels").to_string();
                            return;
                        }
                    },
                    _ => None,
                };
                if let (Some(run), Some(target)) = (run, tracker_ui::RunTarget::of(&self.engine.graph, self.engine.scene_session, node)) {
                    self.track_run =
                        Some(tracker_ui::TrackRunUi { target, run, single, frames: 0, limit, start: frame, t0: std::time::Instant::now() });
                }
            }
        }
    }

    /// Measure buttons: an analysis over a frame range, run frame by frame as a tracking is (the
    /// viewer follows, Esc stops it), or stopped.
    fn measure_command(&mut self, node: usize, c: measure_ui::MeasureCmd) {
        match c {
            measure_ui::MeasureCmd::Stop => {
                // only this node's analysis: a tracking of another node goes on
                if self.track_run.as_ref().is_some_and(|tr| tr.run.node() == node && tr.run.is_analysis()) {
                    if let Some(tr) = self.track_run.take() {
                        self.message = fill(t("Analysis stopped at frame {}"), &[&tr.run.frame()]);
                    }
                }
            }
            measure_ui::MeasureCmd::Analyse { first, last } => {
                if self.track_run.is_some() {
                    return;
                }
                let (first, last) = (first.min(last), first.max(last));
                match adam_engine::measure::MeasureRun::start(&mut self.engine, node, first) {
                    Err(why) => self.message = why,
                    // one frame: done already
                    Ok(run) if first == last => self.message = measure_ui::summary(run.measured, &run.skipped),
                    Ok(run) => {
                        if let Some(target) = tracker_ui::RunTarget::of(&self.engine.graph, self.engine.scene_session, node) {
                            self.track_run = Some(tracker_ui::TrackRunUi { target, run: Box::new(run), single: false, frames: 0, limit: last, start: first, t0: std::time::Instant::now() });
                        }
                    }
                }
            }
        }
    }

    /// CameraTracker buttons: automatic tracking, solve, outputs.
    fn camtrack_command(&mut self, node: usize, c: camtrack_ui::CamCmd) {
        use camtrack_ui::CamCmd;
        let Some(n) = self.engine.graph.get(node) else { return };
        let pos = n.pos;
        let NodeKind::CameraTracker(cp) = n.kind.clone() else { return };
        let in_size = self.engine.graph.passthrough(node).map(|i| self.engine.graph.size(i, &self.engine.sources)).unwrap_or((0, 0));
        match c {
            CamCmd::Stop => self.track_run = None,
            CamCmd::StopSolve => {
                if let Some((_, _, Some(p))) = &self.cam_solve {
                    p.cancel();
                    self.message = t("Stopping the solve…").to_string();
                }
            }
            CamCmd::Track => {
                let Some(range) = self.tl_range else {
                    self.message = t("Tracking needs a sequence or a video").to_string();
                    return;
                };
                if range.1 <= range.0 {
                    return;
                }
                self.engine.set_frame(range.0);
                let target = tracker_ui::RunTarget::of(&self.engine.graph, self.engine.scene_session, node);
                match (adam_engine::camtrack::CamTrackRun::start(&mut self.engine, node, range.0), target) {
                    (Some(r), Some(target)) => {
                        self.camtrack.selected.clear();
                        self.track_run = Some(tracker_ui::TrackRunUi {
                            target,
                            run: Box::new(r),
                            single: false,
                            frames: 0,
                            limit: range.1,
                            start: range.0,
                            t0: std::time::Instant::now(),
                        });
                    }
                    _ => self.message = t("Nothing to track: connect a plate to the CameraTracker").to_string(),
                }
            }
            CamCmd::Solve | CamCmd::Refine => {
                let Some(target) = tracker_ui::RunTarget::of(&self.engine.graph, self.engine.scene_session, node) else { return };
                if self.cam_solve.is_some() || in_size.0 == 0 {
                    return;
                }
                let (tx, rx) = std::sync::mpsc::channel();
                let refine = c == CamCmd::Refine;
                let mut work = cp.clone();
                let progress = (!refine).then(|| std::sync::Arc::new(adam_engine::camtrack::SolveProgress::default()));
                let p = progress.clone();
                std::thread::spawn(move || {
                    let r = if refine { work.refine() } else { work.run_solve_with(in_size.0, in_size.1, p) };
                    let _ = tx.send(r.map(|_| work));
                });
                self.cam_solve = Some((target, rx, progress));
                self.camtrack.selected.clear();
                self.message = t("Solving the camera…").to_string();
            }
            CamCmd::CreateCamera => {
                let Some(camp) = cp.camera_params() else { return };
                let name = format!("Camera{}", self.engine.graph.ids().count() + 1);
                let id = self.engine.graph.add(&name, NodeKind::Camera(Box::new(camp)), vec![None], [pos[0] + 180.0, pos[1]]);
                if let Some(lp) = cp.lens_params() {
                    let lname = format!("LensDistortion{}", self.engine.graph.ids().count() + 1);
                    let src = self.engine.graph.passthrough(node);
                    self.engine.graph.add(&lname, NodeKind::LensDistortion(Box::new(lp)), vec![src, None], [pos[0] + 180.0, pos[1] + 80.0]);
                }
                self.graph_ui.selected = Some(id);
                self.message = fill(t("{} created from the solve"), &[&name]);
            }
            CamCmd::Locators => {
                let pts = cp.world_points();
                let mut made = 0;
                for (k, &i) in self.camtrack.selected.clone().iter().enumerate() {
                    let Some((_, p)) = pts.iter().find(|(t, _)| *t == i) else { continue };
                    let ap = adam_engine::AxisParams { translate: [p[0] as f32, p[1] as f32, p[2] as f32], ..Default::default() };
                    let name = format!("Locator{}", self.engine.graph.ids().count() + 1);
                    self.engine.graph.add(&name, NodeKind::Axis(Box::new(ap)), vec![None], [pos[0] + 180.0 + 20.0 * k as f32, pos[1] + 160.0 + 20.0 * k as f32]);
                    made += 1;
                }
                self.message = fill(t("{} locator(s) created"), &[&made]);
            }
            CamCmd::ExportUsd => {
                let fps = self.engine.graph.fps_or_default() as f64;
                let Some(text) = cp.usda(fps) else { return };
                if let Some(p) = rfd::FileDialog::new().set_title(t("USD scene")).add_filter("USD", &crate::any_case(&["usda"])).set_file_name("camera_track.usda").save_file() {
                    match std::fs::write(&p, text) {
                        Ok(()) => self.message = fill(t("Written: {}"), &[&p.display()]),
                        Err(e) => self.message = fill(t("{}: {}"), &[&p.display(), &e]),
                    }
                }
            }
        }
    }

    /// The Reads the disk thread found changed: marked, and said, when the scene asked about is
    /// still the one open.
    fn read_changes_poll(&mut self, ctx: &egui::Context) {
        let Some((rx, asked_at)) = &self.reload_probe else { return };
        let (session, changed) = match wait_for(rx, *asked_at, ctx.input(|i| i.time), READ_CHANGES_WAIT) {
            Waited::Done(r) => r,
            Waited::Wait => {
                ctx.request_repaint_after(std::time::Duration::from_secs(1));
                return;
            }
            Waited::GiveUp => {
                self.reload_probe = None;
                return;
            }
        };
        self.reload_probe = None;
        if session != self.engine.scene_session {
            return;
        }
        for (uid, probe) in changed {
            let Some(r) =
                self.engine.graph.ids().find(|&i| self.engine.graph.get(i).is_some_and(|n| n.uid == uid && matches!(n.kind, NodeKind::Read { .. })))
            else {
                continue;
            };
            // (reloaded, or given another file, while the disk was asked: the answer is about its old files)
            if !self.engine.read_disk_probe(r).is_some_and(|now| now.same_as(&probe)) {
                continue;
            }
            if self.changed_reads.insert(r) {
                let name = self.engine.graph.get(r).map(|n| n.name.clone()).unwrap_or_default();
                self.message = fill(t("New render on disk for {}: Reload in its panel"), &[&name]);
                trace(&format!("new render detected: {name}"));
            }
        }
    }

    /// The solve running in the background: its result into the node when it is done, unless
    /// that node is gone or another scene is open now (the node at its place is not it).
    fn cam_solve_poll(&mut self, ctx: &egui::Context) {
        let Some((target, rx, _)) = &self.cam_solve else { return };
        let target = *target;
        match rx.try_recv() {
            Ok(r) => {
                self.cam_solve = None;
                let Some(node) = target.find(&self.engine.graph, self.engine.scene_session) else { return };
                match r {
                    Ok(done) => {
                        let summary = done.solve.as_ref().map(|s| (s.rms, s.poses.len()));
                        if let Some(NodeKind::CameraTracker(cp)) = self.engine.graph.get_mut(node).map(|n| &mut n.kind) {
                            *cp = done;
                        }
                        self.engine.graph.rehash(&self.engine.sources);
                        if let Some((rms, frames)) = summary {
                            self.message = fill(t("Camera solved: {} frames, {} px rms"), &[&frames, &format!("{rms:.3}")]);
                        }
                    }
                    Err(e) => self.message = crate::i18n::t_dyn(&e),
                }
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => ctx.request_repaint_after(std::time::Duration::from_millis(200)),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => self.cam_solve = None,
        }
    }

    /// New node baked from a tracker (keyed parameters), next to it, selected.
    fn add_baked(&mut self, kind: NodeKind, keys: adam_engine::tracker::Keys, pos: [f32; 2]) {
        let name = format!("{}{}", kind.label(), self.engine.graph.ids().count() + 1);
        let id = self.engine.graph.add(&name, kind, vec![], pos);
        let nk = keys.len();
        if let Some(n) = self.engine.graph.get_mut(id) {
            n.anim = keys;
        }
        let f = self.engine.graph.frame;
        self.engine.graph.apply_anim(f as f32);
        self.graph_ui.selected = Some(id);
        // (the name the node got: another node may have had the one asked for)
        let name = self.engine.graph.get(id).map_or(name, |n| n.name.clone());
        self.message = fill(t("{} created ({} animated parameters)"), &[&name, &nk]);
    }

    /// One frame of the tracking in progress; the viewer shows it. Esc stops (and does nothing else).
    fn track_step(&mut self, ctx: &egui::Context) {
        let Some(mut tr) = self.track_run.take() else { return };
        // (another scene opened meanwhile: the node at the run's place is not its node)
        let moved = tr.target.find(&self.engine.graph, self.engine.scene_session) != Some(tr.run.node());
        if crate::guide_ui::take_esc(ctx) || moved {
            self.message = if tr.run.is_analysis() { fill(t("Analysis stopped at frame {}"), &[&tr.run.frame()]) } else { fill(t("Tracking stopped at frame {}"), &[&tr.run.frame()]) };
            return;
        }
        let next = tr.run.frame() + tr.run.dir();
        self.engine.set_frame(next);
        let alive = tr.run.step(&mut self.engine);
        tr.frames += 1;
        ctx.request_repaint();
        // a Measure node's analysis: it ends at its last frame, or when the node cannot measure
        if let Some((measured, skipped)) = tr.run.analysis() {
            if !alive {
                self.message = fill(t("Analysis stopped at frame {}"), &[&tr.run.frame()]);
            } else if next == tr.limit {
                self.message = measure_ui::summary(measured, &skipped);
            } else {
                self.track_run = Some(tr);
            }
            return;
        }
        let lost = tr.run.lost();
        if !alive {
            self.message = if lost.is_empty() {
                fill(t("Tracking: track lost at frame {} (error above the limit)"), &[&next])
            } else if lost.len() == 1 {
                // one track, or a planar surface: it is the whole run
                fill(t("Tracking stopped: {}"), &[&tracker_ui::lost_text(&lost)])
            } else {
                fill(t("Tracking stopped, every track lost: {}"), &[&tracker_ui::lost_text(&lost)])
            };
        } else if tr.single || next == tr.limit {
            self.message = if lost.is_empty() {
                fill(t("Tracked {} frame(s)"), &[&tr.frames])
            } else {
                fill(t("Tracked {} frame(s); stopped: {}"), &[&tr.frames, &tracker_ui::lost_text(&lost)])
            };
            let gaps = tr.run.gaps();
            if !gaps.is_empty() {
                self.message.push_str(&fill(t("; without a position (hidden, or no match): {}"), &[&tracker_ui::gaps_text(&gaps)]));
            }
            if let (_, Some(why)) = tr.run.guide() {
                self.message.push_str(&fill(t("; the learned guide stopped: {}"), &[&why]));
            }
        } else {
            if !lost.is_empty() {
                self.message = fill(t("Tracking goes on; stopped: {}"), &[&tracker_ui::lost_text(&lost)]);
            }
            self.track_run = Some(tr);
        }
    }

    /// Matte nodes: results of the model stored, clicks that changed sent, the run going on;
    /// the selected Matte shows its matte as an overlay while it is the viewed node.
    fn matte_step(&mut self, ctx: &egui::Context) {
        let sel = self.graph_ui.selected.filter(|s| matches!(self.engine.graph.get(*s).map(|n| &n.kind), Some(NodeKind::Matte(_))));
        let overlay = sel.filter(|s| self.graph_ui.viewed == Some(*s));
        if let Some(NodeKind::Matte(mp)) = sel.and_then(|s| self.engine.graph.get(s)).map(|n| &n.kind) {
            let model = mp.model.clone();
            self.matte.warm(&model);
        }
        if self.engine.graph.matte_overlay != overlay {
            self.engine.graph.matte_overlay = overlay;
            self.engine.graph.rehash(&self.engine.sources);
        }
        if self.matte.pump(&mut self.engine, ctx, self.tl_range) {
            ctx.request_repaint();
        }
        // Auto Cryptomatte nodes: frames analysed stored, the next one sent (on the graphics card
        // only when it has room for the model)
        let card = self.gpu.use_snapshot().filter(|s| s.total > 0);
        self.aicrypto.gpu_free = card.as_ref().map(|s| s.total.saturating_sub(s.used));
        // Idle model helpers can make room for the analysis.
        self.aicrypto.helpers_held = card.as_ref().map_or(0, |s| s.others.iter().filter(|o| crate::addons_ai::is_model_helper(&o.name)).map(|o| o.mem).sum());
        self.aicrypto.helpers_idle = !self.matte.busy() && self.track_guide.idle();
        self.aicrypto.gpu_total = card.map_or(0, |s| s.total);
        self.aicrypto.renders_active = self.render_queue.active();
        // GEAR_COMP_TEST_AICRYPTO=<node>[,<node>…]: those Auto Cryptomatte nodes analyse the current
        // frame in turn, from 5 s after opening (the graphics card memory stress bench,
        // tools/vram_stress): GEAR_COMP_TEST_AICRYPTO_RUNS analyses in all (1), each
        // GEAR_COMP_TEST_AICRYPTO_GAP seconds after the last one ended (5); GEAR_COMP_TEST_AICRYPTO_OVERLAP=1
        // also asks the next node while one runs (it must be refused, nothing started). Each
        // step goes to the session log under "bench".
        if std::env::var_os("GEAR_COMP_TEST_AICRYPTO").is_some() {
            self.aicrypto_bench_tick();
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        }
        if self.aicrypto.pump(&mut self.engine) {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        if self.aicrypto.take_unload() {
            self.matte.unload();
            self.track_guide.unload();
        }
    }

    fn goto_frame(&mut self, f: i32) {
        // only wait for the frame to load if the viewed branch reads a sequence (otherwise
        // the frame was never loaded: Gear Comp stayed on the old frame, the timeline showed
        // the new one, and a key was set at the wrong place)
        let seq_view = self.graph_ui.viewed.map(|v| self.engine.seq_dependent().contains(&v)).unwrap_or(false);
        if self.has_seq && seq_view && !self.engine.frame_is_ready(f) {
            self.tl_pending = Some(f);
        } else {
            self.tl_pending = None;
            self.engine.set_frame(f);
        }
    }

    fn viewed_size(&self) -> (u32, u32) {
        match self.graph_ui.viewed {
            Some(id) => self.engine.graph.size(id, &self.engine.sources),
            None => (1, 1),
        }
    }

    /// The Write nodes' output folders, for their badge (`Engine::window_issues`): the path is
    /// resolved with the render's rules at every frame (strings), the disk asked when it changes
    /// and every `WRITE_FOLDER_EVERY` otherwise, so a folder made by a render or by hand clears
    /// its warning on its own.
    fn refresh_write_issues(&mut self) {
        let mut folders = std::collections::HashMap::new();
        for id in self.engine.graph.ids().collect::<Vec<_>>() {
            let Some(NodeKind::Write { path, .. }) = self.engine.graph.get(id).map(|n| &n.kind) else { continue };
            if path.trim().is_empty() {
                continue;
            }
            let Ok(resolved) = adam_render::write_output_template(&self.engine, id) else { continue };
            let (at, issues) = match self.write_folders.get(&id) {
                Some((r, at, i)) if *r == resolved && at.elapsed() < WRITE_FOLDER_EVERY => (*at, i.clone()),
                _ => match write_folder_issues(&resolved) {
                    Some(i) => (Instant::now(), i),
                    // not looked at yet: asked again at the next frame, not in 2 s
                    None => (Instant::now() - WRITE_FOLDER_EVERY, Vec::new()),
                },
            };
            folders.insert(id, (resolved, at, issues));
        }
        self.engine.window_issues = folders.iter().filter(|(_, (_, _, i))| !i.is_empty()).map(|(id, (_, _, i))| (*id, i.clone())).collect();
        self.write_folders = folders;
    }

    fn fit(&mut self, vp: egui::Rect, ppp: f32) {
        let (w, h) = self.viewed_size();
        // (anamorphic: as wide as it is shown)
        let w = (w as f32 * self.v2d.par.max(0.01)).round() as u32;
        // side by side stereo: both views fit
        let w = self.stereo.fit_width(&self.engine, w);
        let vw = vp.width() * ppp;
        let vh = vp.height() * ppp;
        let s = (w as f32 / vw).max(h as f32 / vh);
        self.scale = s;
        self.view_x = (w as f32 - vw * s) * 0.5;
        self.view_y = (h as f32 - vh * s) * 0.5;
    }

    /// The Properties tab's content: node `shown`'s settings, or what to do without one.
    fn properties(&mut self, ui: &mut egui::Ui, shown: Option<usize>) {
        let Some(id) = shown else {
            // the selected node's panel was closed: opened again on demand
            if let Some(uid) = self.selected_uid().filter(|_| self.graph_ui.selected.is_some()) {
                ui.weak(t("This node's panel is closed."));
                if ui.button(t("Open its panel")).clicked() {
                    self.panels.open_uid(uid);
                }
                return;
            }
            crate::guide_ui::label(ui, "No node selected.");
            ui.add_space(6.0);
            // the graph's gestures, as a hint rather than a text to read
            ui.add(egui::Label::new(egui::RichText::new(t("Right-click in the graph: add a node.\nDrag from the bottom dot or from an input: connect.\nDrag an input into empty space: disconnect.\nDrop a free node on a wire: insert it.\nCtrl+click on a wire: Dot.\nD: bypass. T: thumbnail. 1-4: viewer. Del: delete.")).weak()).wrap());
            return;
        };
        self.node_properties(ui, id);
    }

    /// Node `id`'s settings (the Properties tab's, or a floating panel's).
    fn node_properties(&mut self, ui: &mut egui::Ui, id: usize) {
        let input_layers = self
            .engine
            .graph
            .get(id)
            .and_then(|n| n.inputs.first().copied().flatten())
            .map(|i| self.engine.graph.layers(i, &self.engine.sources))
            .unwrap_or_default();
        let ocio_displays = self.ocio.as_ref().map(|o| o.displays.clone()).unwrap_or_default();
        let mut want_render = false;
        let mut want_read_back = false;
        let mut want_read_path: Option<String> = None;
        let mut want_reload = false;
        let read_changed = self.changed_reads.contains(&id);
        let mut want_recompose = false;
        let mut want_exr_camera = false;
        let mut want_light_mix = false;
        let node_uid = self.engine.graph.get(id).map(|n| n.uid).unwrap_or(0);
        let raw_meta = self.engine.raw_meta_of(id);
        // a Read of a camera RAW: its RAW section (the development, or the Raw node below that does it)
        let read_raw = self.engine.read_raw_meta(id);
        // (demosaiced by the Gear demosaicing: whether Deep Denoise made it; its demosaicing under way)
        let read_learnt = self.engine.read_raw_learnt(id);
        let read_job = self.engine.raw_job_of(id);
        let write_read_file = self.engine.upstream_file(id);
        let write_read_seq = self.engine.upstream_is_seq(id);
        // what a Write's own range starts from when chosen: the in / out points, the timeline, the frame
        let write_default_range = self.engine.graph.in_out.or(self.tl_range).unwrap_or((self.engine.graph.frame, self.engine.graph.frame));
        // the frames a Write's “Render” writes now, shown in its panel; and the scene's frame rate
        // the panel can change (the timeline's)
        let write_frames = if self.engine.graph.get(id).is_some_and(|n| matches!(n.kind, NodeKind::Write { .. })) { self.render_range(id) } else { (0, 0, false) };
        let scene_fps = adam_render::scene_fps(self.engine.graph.fps);
        let mut write_fps = scene_fps;
        // formats of the graph's images (Constant)
        let read_formats: Vec<(String, u32, u32)> = self
            .engine
            .graph
            .ids()
            .filter(|&i| matches!(self.engine.graph.get(i).map(|n| &n.kind), Some(NodeKind::Read { .. })))
            .map(|i| {
                let (w, h) = self.engine.graph.size(i, &self.engine.sources);
                (self.engine.graph.get(i).map(|n| n.name.clone()).unwrap_or_default(), w, h)
            })
            .collect();
        let tex_status = if self.engine.texture_busy() {
            Some(t("Reading the part in the USD scene…").to_string())
        } else {
            self.engine.texture_error().map(|e| fill(t("USD: {}"), &[&crate::i18n::t_dyn(&e)]))
        };
        // (an Auto Cryptomatte upstream brings its own)
        let crypto_manifests = self.engine.crypto_manifests(id);
        // the Cryptomatte layers that bring their objects' edge colours (an Auto Cryptomatte's)
        let crypto_edges: Vec<String> = self
            .engine
            .graph
            .get(id)
            .and_then(|n| n.inputs.first().copied().flatten())
            .map(|i| self.engine.graph.layers(i, &self.engine.sources).into_iter().filter_map(|l| l.name.strip_suffix("edge0").map(String::from)).collect())
            .unwrap_or_default();
        let img_space = match self.engine.graph.get(id).map(|n| &n.kind) {
            Some(NodeKind::Read { source, .. }) => self.engine.sources.get(*source).and_then(|s| s.image_space),
            _ => None,
        };
        let mut want_space = false;
        // EXR: what its header tells of its colour space (None: not an EXR)
        let exr_tag = match self.engine.graph.get(id).map(|n| &n.kind) {
            Some(NodeKind::Read { source, .. }) => self.engine.sources.get(*source).filter(|s| s.is_exr()).map(|s| (s.exr_tag().cloned(), s.exr_parts_differ())),
            _ => None,
        };
        // PSD / PSB: its layers, and the ones the Read shows unlike the file
        let psd_list = match self.engine.graph.get(id).map(|n| &n.kind) {
            Some(NodeKind::Read { source, psd_layers, .. }) => self.engine.sources.get(*source).and_then(|s| s.psd_layers.clone()).map(|l| (l, psd_layers.clone())),
            _ => None,
        };
        let mut want_psd_view: Option<adam_engine::psd::PsdView> = None;
        let mut want_psd_release = false;
        let mut want_ocio_in = false;
        let mut want_seq: Option<bool> = None;
        // the Read's path as opened here (variables, share table, scene folder)
        let read_resolved = match self.engine.graph.get(id).map(|n| &n.kind) {
            Some(NodeKind::Read { path, .. }) => self.engine.resolve_path(path),
            _ => String::new(),
        };
        // video: (codec and profile, frames, frame rate, width, height)
        let video_info = match self.engine.graph.get(id).map(|n| &n.kind) {
            Some(NodeKind::Read { path, .. }) if adam_engine::is_video_path(path) => adam_engine::clip_summary(&read_resolved).ok(),
            _ => None,
        };
        // sequence or clip: frames found in its files; a missing file or frame
        let read_found = match self.engine.graph.get(id).map(|n| &n.kind) {
            Some(NodeKind::Read { path, .. }) if adam_engine::is_timeline_read(path) => self.engine.seq_range(&read_resolved),
            _ => None,
        };
        let read_missing = self.engine.missing_reads.get(&id).cloned();
        // an EXR render with a camera in its metadata: the Read offers to make a Camera of it
        let read_exr_camera = !read_resolved.is_empty() && adam_engine::exr_camera::is_exr(&read_resolved) && {
            let dir = self.engine.scene_dir();
            let g = &self.engine.graph;
            *self.exr_cam_reads.entry(read_resolved.clone()).or_insert_with(|| adam_engine::exr_camera::read_has_camera(g, id, dir.as_deref()))
        };
        let mut want_reframe = false;
        let source_info: Option<(String, u32, u32, Vec<(String, Vec<String>, bool, bool, String)>)> = match self.engine.graph.get(id).map(|n| n.kind.clone())
        {
            Some(NodeKind::Read { source, .. }) if source < self.engine.sources.len() => {
                let s = &self.engine.sources[source];
                Some((
                    s.name.clone(),
                    s.width,
                    s.height,
                    s.layers.iter().enumerate().map(|(i, l)| (l.name.clone(), l.channels.clone(), s.is_loaded(i), l.float, s.layer_bits.get(i).cloned().unwrap_or_default())).collect(),
                ))
            }
            _ => None,
        };
        let node_size = self.engine.graph.size(id, &self.engine.sources);
        // input format (geometry nodes) and project format
        let in_size = self.engine.graph.passthrough(id).map(|i| self.engine.graph.size(i, &self.engine.sources)).unwrap_or(node_size);
        let linked = self.engine.graph.get(id).map(|n| [1, 2, 3].map(|k| n.inputs.get(k).copied().flatten().is_some())).unwrap_or_default();
        let layer_names: Vec<String> = self.engine.graph.passthrough(id).map(|i| self.engine.graph.layers(i, &self.engine.sources)).unwrap_or_default().into_iter().map(|l| l.name).collect();
        let relight_cam = self.engine.graph.get(id).and_then(|n| n.inputs.get(1).copied().flatten()).is_some();
        let relight_seen = matches!(self.engine.graph.get(id).map(|n| &n.kind), Some(NodeKind::Relight(_))) && self.engine.relight_camera(id).is_some();
        // Z Merge: the layers of its A and B inputs (each one's depth layer is chosen among them)
        let input_layer_names: [Vec<String>; 2] = [0, 1].map(|k| match self.engine.graph.get(id).filter(|n| matches!(n.kind, NodeKind::ZMerge(_))).and_then(|n| n.inputs.get(k).copied().flatten()) {
            Some(i) => self.engine.graph.layers(i, &self.engine.sources).into_iter().map(|l| l.name).collect(),
            None => Vec::new(),
        });
        // Bokeh: the camera on its camera input (name, lens at this frame)
        let bokeh_lens = adam_engine::bokeh::camera_lens(&self.engine.graph, id, self.engine.graph.frame)
            .map(|l| (self.engine.graph.get(l.camera).map(|c| c.name.clone()).unwrap_or_default(), l));
        // VectorBlur: layers of the vectors input if connected
        let vec_layers: Vec<String> = match self.engine.graph.get(id).and_then(|n| n.inputs.get(1).copied().flatten()) {
            Some(v) => self.engine.graph.layers(v, &self.engine.sources).into_iter().map(|l| l.name).collect(),
            None => layer_names.clone(),
        };
        // Caustics: the bake described next to the connected texture
        let caus_tex = match self.engine.graph.get(id).map(|n| &n.kind) {
            Some(NodeKind::Caustics(_)) => self.engine.graph.get(id).and_then(|n| n.inputs.get(1).copied().flatten()),
            _ => None,
        };
        let caus_bake = caus_tex.map(|t| self.engine.caustics_bake(t));
        let mut caus_action: Option<CausAction> = None;
        let (cur_frame, track_running) = (self.engine.graph.frame, self.track_run.is_some());
        let mut track_cmd: Option<tracker_ui::TrackCmd> = None;
        let mut cam_cmd: Option<camtrack_ui::CamCmd> = None;
        let mut cam_goto: Option<i32> = None;
        // Measure: whether its value at this frame is up to date (asked before the panel borrows
        // the node)
        let measure_ctx = match self.engine.graph.get(id).map(|n| (&n.kind, n.name.clone())) {
            Some((NodeKind::Measure(_), name)) => Some(measure_ui::PanelCtx {
                name,
                frame: cur_frame,
                in_out: self.engine.graph.in_out.or(self.tl_range),
                size: in_size,
                running: track_running,
                own_run: self.track_run.as_ref().is_some_and(|tr| tr.run.node() == id && tr.run.is_analysis()),
                freshness: self.engine.measure_freshness(id),
            }),
            _ => None,
        };
        let mut measure_cmd: Option<measure_ui::MeasureCmd> = None;
        // the solve's progress: None when none runs, Some(None) when it cannot tell (a Refine)
        let cam_solving = self.cam_solve.as_ref().map(|(_, _, p)| p.as_ref().and_then(|p| p.fraction()));
        // a model being downloaded (any node's): its row follows the progress
        if model_files::poll() {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
        }
        let guide_states = self.track_guide.states();
        let mut matte_cmd: Option<matte_ui::MatteCmd> = None;
        let mut aicrypto_cmd: Option<aicrypto_ui::AiCryptoCmd> = None;
        let mut geo_reload = false;
        // ReadGeo: state of its meshes (asked before the panel borrows the node)
        let geo_info = match self.engine.graph.get(id).map(|n| n.kind.clone()) {
            Some(NodeKind::ReadGeo(gp)) => Some(self.engine.readgeo_info(&gp)),
            _ => None,
        };
        // Position to Points: its cloud when read (asked before the panel borrows the node)
        let points_read = self.engine.point_cloud_read(id).map(|c| (c.len(), c.step));
        // HardShuffle: layers of inputs B and A
        let hs_layers: [Vec<adam_engine::LayerDesc>; 2] =
            [0usize, 1].map(|k| self.engine.graph.get(id).and_then(|n| n.inputs.get(k).copied().flatten()).map(|i| self.engine.graph.layers(i, &self.engine.sources)).unwrap_or_default());
        // FrameHold / FrameRange: frame range of their input
        let time_node = matches!(self.engine.graph.get(id).map(|n| &n.kind), Some(NodeKind::FrameHold(_) | NodeKind::FrameRange(_)));
        let input_range = if time_node { self.engine.graph.passthrough(id).and_then(|i| self.engine.frame_range_of(i)) } else { None };
        // TemporalSmooth: the frames its image was averaged from (asked before the panel borrows the node)
        let smooth_used = self.engine.temporal_smooth_used(id);
        // Text: its message with the tokens replaced at this frame
        let text_preview = self.engine.text_message(id);
        // "mask" input: its channels (layer.channel), selectable as a mask
        let mask_slot =self.engine.graph.get(id).and_then(|n| n.kind.input_names().iter().position(|s| *s == "mask"));
        let mask_choices: Vec<(String, u8, String)> = match mask_slot {
            Some(k) => {
                let src = self.engine.graph.get(id).and_then(|n| n.inputs.get(k).copied().flatten());
                let layers = src.map(|m| self.engine.graph.layers(m, &self.engine.sources)).unwrap_or_default();
                let mut v: Vec<(String, u8, String)> = Vec::new();
                for (c, ch) in ["red", "green", "blue", "alpha"].iter().enumerate() {
                    v.push((String::new(), c as u8, format!("rgba.{ch}")));
                }
                v.push((String::new(), 4, "rgba.luminance".into()));
                for l in layers.iter().filter(|l| l.name != adam_engine::RGBA) {
                    for (c, ch) in l.channels.iter().enumerate().take(4) {
                        v.push((l.name.clone(), c as u8, format!("{}.{}", l.name, ch)));
                    }
                }
                v
            }
            None => Vec::new(),
        };
        // why an OFX node passes its input through (its plug-in missing or failing)
        let ofx_error = self.engine.ofx_error(id).map(str::to_string);
        // a Kernel node's errors (naga's, or the graphics driver's once compiled)
        let kernel_errors = match self.engine.graph.get(id).map(|n| &n.kind) {
            Some(NodeKind::Kernel(kp)) => self.engine.kernel_errors(kp),
            _ => Vec::new(),
        };
        // Add-on Task: the tasks, the run's state and the node's issues (asked before the panel
        // borrows the node), and what its panel asks for
        let workflow_ctx = match self.engine.graph.get(id).map(|n| &n.kind) {
            Some(NodeKind::Workflow(_)) => Some(crate::workflow_ui::context(ui.ctx(), &mut self.engine, id, &mut self.graph_ui.acted)),
            _ => None,
        };
        let mut workflow_cmd: Option<crate::workflow_ui::Cmd> = None;
        // DiskCache: its range, the frames already on disk, its Precache job
        let disk_cache_ctx = match self.engine.graph.get(id).map(|n| &n.kind) {
            Some(NodeKind::DiskCache(_)) => Some(self.disk_cache_context(id)),
            _ => None,
        };
        let mut disk_cache_cmd: Option<crate::disk_cache_ui::Cmd> = None;
        // the scene's views, for the view nodes' menus
        let scene_views = self.engine.graph.views.clone();
        // what is wrong with the node (the graph badge's messages), said before its settings; a
        // Kernel's code errors are left to its own panel, which shows them with their lines
        let kernel_texts: Vec<String> = match self.engine.graph.get(id).map(|n| &n.kind) {
            Some(NodeKind::Kernel(kp)) => {
                let mut v: Vec<String> = adam_engine::kernel::check_cached(&kp.source).err().unwrap_or_default().iter().map(|d| d.short()).collect();
                v.extend(kernel_errors.iter().map(|d| d.short()));
                v
            }
            _ => Vec::new(),
        };
        let issues: Vec<adam_engine::Issue> = self.engine.node_issues(id).into_iter().filter(|i| !kernel_texts.contains(&i.text)).collect();
        // settings of a fresh node of this type, for Reset (None: the node is its content)
        let fresh = self.engine.graph.get(id).and_then(|n| graph_ui::reset_kind(&self.engine, &n.kind));
        let Some(node) = self.engine.graph.get_mut(id) else {
            return;
        };
        for i in &issues {
            let col = if i.severity == adam_engine::Severity::Error { ui.visuals().error_fg_color } else { ui.visuals().warn_fg_color };
            // at the labels' size (it was the 9.75 px small text): what is wrong with the node is the
            // first thing to read in its panel
            ui.add(egui::Label::new(egui::RichText::new(format!("⚠ {}", crate::i18n::t_dyn(&i.text))).size(crate::gear_theme::look().text_size - 1.0).color(col)).wrap());
        }
        let mut renamed: Option<(String, String)> = None;
        ui.horizontal(|ui| {
            // the node's colour (Gear: a 24 px square, 6 px corners)
            let col = node.color.map(|c| egui::Color32::from_rgb(c[0], c[1], c[2])).unwrap_or_else(|| graph_ui::kind_color(&node.kind));
            let (sq, _) = ui.allocate_exact_size(egui::vec2(24.0, 24.0), egui::Sense::hover());
            ui.painter().rect_filled(sq, 6.0, col);
            ui.heading(crate::workflow_ui::type_name(&node.kind));
            // the name before editing: expressions reading this node follow the new one
            let old_id = egui::Id::new(("adam_name_before", id));
            // the name fills what is left beside Reset, measured in the interface language: Reset
            // ends where the rows under it do (a fixed 84 left it 30 px short of them in English)
            let reset_w = if fresh.is_some() {
                let text = ui.painter().layout_no_wrap(t("Reset").to_string(), egui::TextStyle::Button.resolve(ui.style()), egui::Color32::PLACEHOLDER);
                text.size().x + 2.0 * ui.spacing().button_padding.x + ui.spacing().item_spacing.x
            } else {
                0.0
            };
            let w = (ui.available_width() - reset_w).max(60.0);
            let r = ui.add(egui::TextEdit::singleline(&mut node.name).desired_width(w));
            if r.gained_focus() {
                ui.data_mut(|d| d.insert_temp(old_id, node.name.clone()));
            }
            if r.lost_focus() {
                if let Some(old) = ui.data_mut(|d| d.remove_temp::<String>(old_id)).filter(|o| *o != node.name) {
                    renamed = Some((old, node.name.clone()));
                }
            }
            if let Some(fresh) = fresh {
                if crate::guide_ui::button(ui, "Reset").on_hover_text(t("Back to the default settings (the node's file, scene or program stay)")).clicked() {
                    node.kind = fresh;
                    node.params = node.kind.default_params();
                    node.anim.clear();
                }
            }
        });
        if let Some((old, new)) = renamed {
            // a name free and not empty (else it keeps its own), then the expressions follow it
            let new = self.engine.graph.free_name(id, &old, &new);
            if let Some(n) = self.engine.graph.get_mut(id) {
                n.name = new.clone();
            }
            self.engine.graph.rename_in_expressions(&old, &new);
        }
        // which node arrives at each named input (a Merge: A, B, mask), as the wires' labels say
        if let Some(n) = self.engine.graph.get(id) {
            let names = n.kind.input_names();
            if names.iter().filter(|s| !s.is_empty()).count() >= 2 {
                let parts: Vec<String> = names
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| !s.is_empty())
                    .map(|(k, s)| {
                        let src = n.inputs.get(k).copied().flatten().and_then(|i| self.engine.graph.get(i)).map_or_else(|| "—".to_string(), |m| m.name.clone());
                        format!("{s}: {src}")
                    })
                    .collect();
                ui.weak(parts.join("   ·   "));
            }
        }
        let frame = self.engine.graph.frame;
        let Some(node) = self.engine.graph.get_mut(id) else {
            return;
        };
        // free text under the node in the graph (a Dot: the title of its thumbnail)
        ui.horizontal(|ui| {
            crate::sections::label(ui, "label");
            let hint = if node.kind == NodeKind::Dot { t("automatic: Read / Shuffle above") } else { t("free text, shown under the node") };
            ui.add(egui::TextEdit::singleline(&mut node.label).hint_text(hint).desired_width(f32::INFINITY));
        });
        // (wrapped: a row wider than the block would widen every row under it)
        ui.horizontal_wrapped(|ui| {
            crate::guide_ui::checkbox(ui, &mut node.disabled, "bypass (D)");
            if node.kind == NodeKind::Dot {
                crate::guide_ui::checkbox(ui, &mut node.stamp, "thumbnail (T)");
            } else {
                crate::guide_ui::checkbox(ui, &mut node.thumb, "thumbnail (T)");
            }
            crate::guide_ui::checkbox(ui, &mut node.hide_input, "hide inputs (Alt+H)");
            if node.kind.input_names().contains(&"mask") {
                crate::guide_ui::checkbox(ui, &mut node.hide_mask, "hide mask (Alt+Shift+H)");
            }
        });
        let is_crypto = matches!(node.kind, NodeKind::Cryptomatte { .. });
        if !mask_choices.is_empty() && !is_crypto {
            let cur = &node.mask_ch;
            let cur_label = mask_choices
                .iter()
                .find(|(l, c, _)| (l.is_empty() && (cur.layer.is_empty() || cur.layer == adam_engine::RGBA) || *l == cur.layer) && *c == cur.channel)
                .map(|x| x.2.clone())
                .unwrap_or_else(|| format!("{}.{}", if cur.layer.is_empty() { "rgba" } else { &cur.layer }, cur.channel));
            ui.horizontal(|ui| {
                crate::sections::label(ui, "mask channel");
                crate::combo::show(ui, egui::ComboBox::from_id_salt(("mask_ch", id)).selected_text(cur_label).height(400.0), |ui| {
                    for (l, c, label) in &mask_choices {
                        let on = node.mask_ch.layer == *l && node.mask_ch.channel == *c;
                        if crate::combo::label(ui, on, label.as_str()) {
                            node.mask_ch = adam_engine::MaskChannel { layer: l.clone(), channel: *c };
                        }
                    }
                });
            });
        }
        ui.separator();
        let grade_def = NodeKind::Grade.default_params();
        if node.kind.combines_mask() && !is_crypto {
            crate::sections::band(ui, "Mask");
            let mode = &mut node.params[adam_engine::MASK_MODE];
            let has_mask = node.inputs.get(1).copied().flatten().is_some();
            ui.horizontal(|ui| {
                ui.label(if has_mask { t("Mask connected:") } else { t("Mask (right input):") });
                for (k, name) in ["add", "subtract", "intersect"].iter().enumerate() {
                    if ui.selectable_label((*mode as usize) == k, t(*name)).clicked() {
                        *mode = k as f32;
                    }
                }
            });
            if has_mask {
                ui.weak(match *mode as usize {
                    1 => t("result = connected mask − this node"),
                    2 => t("result = connected mask × this node"),
                    _ => t("result = connected mask + this node"),
                });
            }
            crate::sections::end_band(ui);
        }
        let has_map = node.inputs.get(1).copied().flatten().is_some();
        let kernel_has_input = matches!(&node.kind, NodeKind::Kernel(kp) if kp.inputs > 0 && node.inputs.first().copied().flatten().is_some());
        let mut expr_to_kernel: Option<Box<adam_engine::KernelParams>> = None;
        let mut want_decal_fit = false;
        let mut want_tex_usd = false;
        let p = &mut node.params;
        match &mut node.kind {
            NodeKind::Read { path, on_missing, first, last, before, after, frame_offset, raw, exr_space, .. } => {
                // what was read, for the file line and the render passes
                let multi = source_info.as_ref().is_some_and(|s| s.3.len() > 1);
                let common = source_info.as_ref().and_then(|s| s.3.first().map(|l| l.4.clone()).filter(|b| !b.is_empty() && s.3.iter().all(|l| l.4 == *b)));
                let mut band = 0usize;
                // —— File: where it comes from, what it is
                crate::sections::section(ui, "read_file", "File", crate::sections::FILE, &mut band, |ui| {
                    ui.horizontal(|ui| {
                        if crate::guide_ui::button(ui, "Choose file…").on_hover_text(t("or drop a file on the node")).clicked() {
                            if let Some(p) = rfd::FileDialog::new().add_filter(t("Images and videos"), &any_case(&media_exts())).pick_file() {
                                self.read_path_edit = p.to_string_lossy().to_string();
                                want_read_path = Some(self.read_path_edit.clone());
                            }
                        }
                        let reload_label = if read_changed { t("Reload (new render)") } else { t("Reload") };
                        let reload = ui.add(egui::Button::new(reload_label)).on_hover_text(t("Re-reads the file(s) and the frame range: only the frames that changed are copied and decoded again"));
                        crate::guide_ui::mark(ui.ctx(), ui.layer_id(), reload_label, reload.rect);
                        if reload.clicked() {
                            want_reload = true;
                        }
                    });
                    // the path, right under the button that fills it: taken when the field is left
                    // (Enter, Tab, a click elsewhere), put back on Esc. While nobody types in it, it
                    // follows the node (a drop, an undo, a script, a frame turned into a sequence)
                    let editing = self.read_path_edit_for == Some(id);
                    let esc = editing && ui.input(|i| i.key_pressed(egui::Key::Escape));
                    if !editing || esc {
                        self.read_path_edit = path.clone();
                    }
                    // Gear: at rest, the path cut in its middle (the file's name stays seen), whole in
                    // the tooltip, copied by a right click; a click opens it for typing
                    let te_id = egui::Id::new(("read_path_field", id));
                    let size = egui::vec2(ui.available_width(), ui.spacing().interact_size.y);
                    let has_focus = ui.memory(|m| m.has_focus(te_id));
                    if editing || has_focus || path.is_empty() {
                        let te = ui.add_sized(size, egui::TextEdit::singleline(&mut self.read_path_edit).id(te_id).hint_text(t("path of the image, the clip or the sequence (frame_####.exr)")));
                        if te.lost_focus() && !esc && self.read_path_edit.trim() != path.as_str() {
                            want_read_path = Some(self.read_path_edit.clone());
                        }
                        self.read_path_edit_for = te.has_focus().then_some(id);
                    } else {
                        let pal = crate::gear_theme::look().pal;
                        let (rect, r) = ui.allocate_exact_size(size, egui::Sense::click());
                        let r = r.on_hover_cursor(egui::CursorIcon::Text).on_hover_text(path.as_str());
                        let fill = if r.hovered() { ui.visuals().widgets.hovered.bg_fill } else { ui.visuals().widgets.inactive.bg_fill };
                        ui.painter().rect_filled(rect, ui.visuals().widgets.inactive.corner_radius, fill);
                        let font = egui::TextStyle::Body.resolve(ui.style());
                        let pad = ui.spacing().button_padding.x;
                        let shown = crate::sections::middle_ellipsis(ui, path, &font, rect.width() - 2.0 * pad);
                        ui.painter().text(egui::pos2(rect.left() + pad, rect.center().y), egui::Align2::LEFT_CENTER, shown, font, pal.ink);
                        if r.clicked() {
                            ui.memory_mut(|m| m.request_focus(te_id));
                            self.read_path_edit_for = Some(id);
                        }
                        r.context_menu(|ui| {
                            if ui.button(t("Copy the path")).clicked() {
                                ui.ctx().copy_text(path.clone());
                                ui.close();
                            }
                        });
                    }
                    if let Some(m) = &read_missing {
                        ui.colored_label(crate::theme::error(), crate::i18n::t_dyn(m));
                    }
                    if read_changed {
                        ui.colored_label(crate::theme::warn(), t("New render on disk"));
                    }
                    if read_exr_camera
                        && crate::guide_ui::button(ui, "Create Camera from metadata")
                            .on_hover_text(t("A Camera beside this Read, from the camera the render writes in its EXR metadata at every frame: cards, points and projections line up with the render."))
                            .clicked()
                    {
                        want_exr_camera = true;
                    }
                    // what was read: name, size, depth (and its layers when there are several)
                    if let Some((name, w, h, layers)) = &source_info {
                        if video_info.is_none() {
                            let file = std::path::Path::new(name).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| name.clone());
                            let mut line = fill(t("{} × {}"), &[w, h]);
                            if let Some(b) = &common {
                                line = format!("{line} · {b}");
                            }
                            if layers.len() > 1 {
                                line = format!("{line} · {}", fill(t("{} layers"), &[&layers.len()]));
                            }
                            ui.weak(format!("{file}\n{line}"));
                        }
                    }
                    let mut is_seq = adam_engine::seq::is_pattern(path);
                    if let Some(v) = video_info.as_ref() {
                        // video: read as a sequence (frames 1..N)
                        ui.weak(fill(t("Video: {}, {} frames, {} fps, {} × {}"), &[&v.0, &v.1.to_string(), &format!("{:.3}", v.2).trim_end_matches('0').trim_end_matches('.').to_string(), &v.3.to_string(), &v.4.to_string()]));
                        // all file details (depth, chroma, color, timecode, metadata)
                        egui::CollapsingHeader::new(t("Clip information")).id_salt("clip_info").default_open(false).show(ui, |ui| {
                            egui::Grid::new("clip_info_grid").num_columns(2).striped(true).show(ui, |ui| {
                                for (k, val) in adam_engine::clip_details(&read_resolved) {
                                    ui.weak(crate::i18n::t_dyn(&k));
                                    ui.label(crate::i18n::t_dyn(&val));
                                    ui.end_row();
                                }
                            });
                        });
                    } else if (is_seq || crate::sections::looks_numbered(path))
                        && crate::guide_ui::checkbox(ui, &mut is_seq, "Sequence").on_hover_text(t("Unchecked: only this image (a still whose name looks like a sequence)")).changed()
                    {
                        want_seq = Some(is_seq);
                    }
                    // sequence or clip: its frame range, what shows outside it and for a missing frame
                    if is_seq || video_info.is_some() {
                        use adam_engine::{MissingFrame, OutOfRange};
                        let custom = first.is_some() || last.is_some() || *frame_offset != 0 || *before != OutOfRange::Hold || *after != OutOfRange::Hold || *on_missing != MissingFrame::Hold;
                        egui::CollapsingHeader::new(t("Frame range")).id_salt(("read_range", id)).default_open(custom).show(ui, |ui| {
                            egui::Grid::new(("read_range_grid", id)).num_columns(2).show(ui, |ui| {
                                for (label, v, found) in [("first frame", &mut *first, read_found.map(|r| r.0)), ("last frame", &mut *last, read_found.map(|r| r.1))] {
                                    crate::guide_ui::label(ui, label);
                                    ui.horizontal(|ui| {
                                        let mut set = v.is_some();
                                        if ui.checkbox(&mut set, "").on_hover_text(t("Unchecked: the frames found in the files")).changed() {
                                            *v = if set { Some(v.or(found).unwrap_or(1)) } else { None };
                                            want_reframe = true;
                                        }
                                        match v {
                                            Some(x) => want_reframe |= crate::numfield::add(ui, egui::DragValue::new(x)).changed(),
                                            None => {
                                                ui.weak(found.map(|f| fill(t("from the files: {}"), &[&f])).unwrap_or_else(|| t("no frame found").to_string()));
                                            }
                                        }
                                    });
                                    ui.end_row();
                                }
                                crate::guide_ui::label(ui, "frame offset");
                                want_reframe |= crate::numfield::add(ui, egui::DragValue::new(frame_offset)).on_hover_text(t("Frame f of the timeline shows frame f − offset of the files")).changed();
                                ui.end_row();
                                let names = [(OutOfRange::Hold, "hold the first / last frame"), (OutOfRange::Loop, "loop"), (OutOfRange::Bounce, "bounce (back and forth)"), (OutOfRange::Black, "black")];
                                for (label, v, salt) in [("before the range", &mut *before, "read_before"), ("after the range", &mut *after, "read_after")] {
                                    crate::guide_ui::label(ui, label);
                                    let shown = names.iter().find(|n| n.0 == *v).map(|n| t(n.1)).unwrap_or_default();
                                    crate::combo::show(ui, egui::ComboBox::from_id_salt((salt, id)).selected_text(shown), |ui| {
                                        for (o, name) in names {
                                            want_reframe |= crate::combo::value(ui, v, o, t(name)).changed();
                                        }
                                    });
                                    ui.end_row();
                                }
                                if is_seq {
                                    let names = [
                                        (MissingFrame::Hold, "hold the frame before"),
                                        (MissingFrame::Nearest, "nearest frame"),
                                        (MissingFrame::Black, "black"),
                                        (MissingFrame::Error, "error (the render fails)"),
                                    ];
                                    crate::guide_ui::label(ui, "missing frame");
                                    let shown = names.iter().find(|n| n.0 == *on_missing).map(|n| t(n.1)).unwrap_or_default();
                                    crate::combo::show(ui, egui::ComboBox::from_id_salt(("read_missing", id)).selected_text(shown), |ui| {
                                        for (m, name) in names {
                                            want_reframe |= crate::combo::value(ui, on_missing, m, t(name)).changed();
                                        }
                                    });
                                    ui.end_row();
                                }
                            });
                        });
                    }
                });

                // —— RAW: the development of a camera RAW, done by the Read itself
                if let Some(meta) = read_raw.as_deref() {
                    crate::sections::section(ui, "read_raw", "RAW", crate::sections::COLOUR, &mut band, |ui| match raw {
                        Some(rp) => {
                            if let Some((done, step)) = read_job {
                                // the picture these settings ask for, on its way (the viewer shows the one before)
                                ui.add(egui::ProgressBar::new(done).text(fill(t("{} · {} %"), &[&t(step), &((done * 100.0) as u32)])).fill(crate::theme::accent()));
                            }
                            geo_ui::raw_panel(ui, rp, Some(meta), Some(read_learnt))
                        }
                        // a scene made before: the Raw node below develops it
                        None => {
                            ui.add(egui::Label::new(egui::RichText::new(t("Not developed here: the Raw node below this Read develops it.")).weak()).wrap());
                            if crate::guide_ui::button(ui, "Develop in this Read")
                                .on_hover_text(t("The Read develops its RAW itself; a Raw node below it then lets the image through."))
                                .clicked()
                            {
                                *raw = Some(Box::new(adam_engine::raw::RawParams::for_read()));
                            }
                        }
                    });
                }

                // —— Colour: how the file's values become the graph's
                crate::sections::section(ui, "read_colour", "Color space", crate::sections::COLOUR, &mut band, |ui| {
                    // PNG / JPEG / TIFF / PSD: input color space (automatic = from the ICC profile)
                    if let Some((_, detected)) = img_space {
                        let auto = fill(t("Automatic ({})"), &[&detected.label()]);
                        let cur = adam_engine::image_io::InputSpace::from_code(p[0]).map(|s| s.label().to_string()).unwrap_or_else(|| auto.clone());
                        ui.horizontal(|ui| {
                            crate::sections::label(ui, "Input colorspace");
                            crate::combo::show(ui, egui::ComboBox::from_id_salt("read_space").selected_text(cur).height(600.0), |ui| {
                                let mut v = p[0];
                                crate::combo::value(ui, &mut v, 0.0, auto.clone());
                                for s in adam_engine::image_io::InputSpace::ALL {
                                    crate::combo::value(ui, &mut v, s.code(), s.label());
                                }
                                if v != p[0] {
                                    p[0] = v;
                                    want_space = true;
                                }
                            });
                        });
                        if matches!(adam_engine::image_io::InputSpace::from_code(p[0]), Some(adam_engine::image_io::InputSpace::OutputAcesSrgb | adam_engine::image_io::InputSpace::OutputAcesRec709)) {
                            ui.horizontal_top(|ui| {
                                crate::sections::skip_label(ui);
                                ui.add(egui::Label::new(egui::RichText::new(t("Shown as a player shows it (the viewer's ACES view undone). Its whites become very bright values: for a blur or a glow on them, choose sRGB.")).weak()).wrap());
                            });
                        }
                    }
                    if let Some((tag, differ)) = &exr_tag {
                        exr_space_ui::row(ui, exr_space, tag.as_ref(), *differ);
                    }
                    // any other colour space of the OCIO config (EXR in ACES2065-1, camera log…)
                    ui.horizontal(|ui| {
                        crate::sections::skip_label(ui);
                        if crate::guide_ui::button(ui, "Convert from an OCIO colour space")
                            .on_hover_text(t("Adds an OCIOColorSpace node after this Read, its output in the graph's scene-linear space: choose the file's colour space in its “in” menu."))
                            .clicked()
                        {
                            want_ocio_in = true;
                        }
                    });
                });

                // —— Photoshop: the layers shown, chosen once, then the panel put away
                if let Some((list, view)) = &psd_list {
                    if !list.is_empty() {
                        crate::sections::section(ui, "read_psd", "Photoshop", crate::sections::PHOTOSHOP, &mut band, |ui| {
                            let mode_id = egui::Id::new(("psd_mode", id));
                            let mut choosing = ui.data(|d| d.get_temp::<bool>(mode_id)).unwrap_or(false);
                            ui.horizontal(|ui| {
                                if crate::sections::switch(ui, &mut choosing).on_hover_text(t("Shows the file's layers to choose those shown. Turned off, the image stays as chosen and the layers' thumbnails leave memory.")).changed() {
                                    ui.data_mut(|d| d.insert_temp(mode_id, choosing));
                                    if !choosing {
                                        want_psd_release = true;
                                    }
                                }
                                ui.label(t("Choose the layers"));
                            });
                            let changes = view.shown.len() + view.masks.len();
                            if changes == 0 {
                                ui.weak(fill(t("The file's flattened image · {} layers"), &[&list.len()]));
                            } else {
                                ui.weak(fill(t("Composed from the layers · {} change(s)"), &[&changes]));
                            }
                            // always there, greyed while nothing changed: easy to find
                            if ui
                                .add_enabled(changes > 0, egui::Button::new(t("Reset the layers")))
                                .on_hover_text(t("Every layer and mask as in the file (Photoshop's flattened image)"))
                                .on_disabled_hover_text(t("The layers are as in the file"))
                                .clicked()
                            {
                                want_psd_view = Some(adam_engine::psd::PsdView::default());
                            }
                            if choosing {
                                if let Some(v) = crate::psd_panel::show(ui, id, &read_resolved, list, view) {
                                    want_psd_view = Some(v);
                                }
                            }
                        });
                    }
                }

                // —— Render passes: only for a file that has several (a multi-layer EXR)
                if let Some((_, _, _, layers)) = source_info.as_ref().filter(|_| multi) {
                    crate::sections::section(ui, "read_passes", "Render passes", crate::sections::PASSES, &mut band, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            if crate::guide_ui::button(ui, "Recompose (lobes) — Alt+A")
                                .on_hover_text(t("Builds the diffuse / specular / coat tree: direct, indirect, albedo, Light, Lobe ×, then the sum with emission and led."))
                                .clicked()
                            {
                                want_recompose = true;
                            }
                            if crate::guide_ui::button(ui, "Light Mixer — Alt+L")
                                .on_hover_text(t("Relights the render live: each light pass with its colour and exposure, in the Light Mixer panel."))
                                .clicked()
                            {
                                want_light_mix = true;
                                ui.ctx().request_repaint();
                            }
                        });
                        // GEAR_COMP_TEST_LAYERS_OPEN: the list open (captures of a panel that scrolls)
                        let mut layers_header = egui::CollapsingHeader::new(fill(t("{} layers"), &[&layers.len()])).id_salt(("read_layers", id)).default_open(false);
                        if std::env::var_os("GEAR_COMP_TEST_LAYERS_OPEN").is_some() {
                            layers_header = layers_header.open(Some(true));
                        }
                        layers_header.show(ui, |ui| {
                            egui::ScrollArea::vertical().max_height(ui.ctx().content_rect().height() * 0.4).show_gutter(ui, |ui| {
                                for (name, chans, loaded, float, bits) in layers {
                                    // file bit depth (otherwise the one kept in memory)
                                    let depth = if common.is_some() {
                                        String::new()
                                    } else if !bits.is_empty() {
                                        format!("  {bits}")
                                    } else if *float {
                                        "  f32".into()
                                    } else {
                                        String::new()
                                    };
                                    ui.label(format!("{} {}  [{}]{}", if *loaded { "●" } else { "○" }, name, chans.join(","), depth));
                                }
                            });
                        });
                    });
                }
            }
            NodeKind::Dot => {
                crate::guide_ui::label(ui, "Dot: redirects a wire, computes nothing.");
            }
            // groups: their panel after the match (groups_ui.rs)
            NodeKind::Group(_) | NodeKind::GroupInput(_) | NodeKind::GroupOutput => {}
            // a node type of a newer Gear Comp: shown, kept, saved back as it was
            NodeKind::Unknown { kind, ron, .. } => {
                ui.colored_label(crate::graph_ui::UNKNOWN_COLOR, fill(t("Node type unknown to this version of Gear Comp: {} (kept as it is; its first input passes through)"), &[kind]));
                ui.add(egui::TextEdit::multiline(&mut ron.as_str()).desired_width(f32::INFINITY).font(egui::TextStyle::Monospace));
            }
            NodeKind::LobeLight => {
                crate::guide_ui::label(ui, "Lobe light = (direct + indirect) ÷ original albedo.");
                crate::guide_ui::label(ui, "Action point 3: connect here to adjust the light.");
                crate::guide_ui::label(ui, "Where the albedo is zero (< 0.0001), the light passes through unchanged.");
            }
            NodeKind::LobeRebuild => {
                crate::guide_ui::label(ui, "Lobe = light × retouched albedo.");
                crate::guide_ui::label(ui, "“alb. orig” input: original albedo (protects zero-albedo areas).");
            }
            NodeKind::Shuffle { layer } => {
                crate::sections::band(ui, "Layer");
                ui.label("in → rgba");
                let shown = if layer.is_empty() { t("none").to_string() } else { layer.clone() };
                crate::combo::show(ui, egui::ComboBox::from_id_salt("shuffle_layer").selected_text(shown), |ui| {
                    // none: black (Shuffle convention)
                    crate::combo::value(ui, layer, String::new(), t("none"));
                    for l in &input_layers {
                        crate::combo::value(ui, layer, l.name.clone(), format!("{} [{}]", l.name, l.channels.join(",")));
                    }
                });
            }
            NodeKind::Grade => {
                // like the Grade of the menu: each group on its band of grey
                let mut band = 0usize;
                crate::sections::setting(ui, "Correction", &mut band, |ui| {
                    knob(ui, &mut p[0], -1.0..=1.0, "blackpoint", grade_def[0]);
                    knob(ui, &mut p[1], 0.0..=2.0, "whitepoint", grade_def[1]);
                    knob(ui, &mut p[2], -1.0..=1.0, "lift", grade_def[2]);
                    knob(ui, &mut p[3], 0.0..=2.0, "gain", grade_def[3]);
                    knob(ui, &mut p[4], 0.0..=2.0, "multiply", grade_def[4]);
                    knob(ui, &mut p[5], -1.0..=1.0, "offset", grade_def[5]);
                    knob(ui, &mut p[6], 0.2..=1.8, "gamma", grade_def[6]);
                });
                crate::sections::setting(ui, "Mix", &mut band, |ui| {
                    knob(ui, &mut p[7], 0.0..=1.0, "mix", grade_def[7]);
                    let mut inv = p[8] > 0.5;
                    crate::guide_ui::checkbox(ui, &mut inv, "invert mask");
                    p[8] = if inv { 1.0 } else { 0.0 };
                });
            }
            NodeKind::ColorGrade(gp) => grade_panel(ui, gp),
            NodeKind::ColorOp(cp) => color_op_panel(ui, cp),
            NodeKind::GradeClassic(np) => crate::grade_classic_ui::panel(ui, np),
            NodeKind::Invert(ip) => {
                crate::sections::band(ui, "Channels");
                ui.horizontal(|ui| {
                    crate::guide_ui::label(ui, "channels");
                    for (k, name) in ["r", "g", "b", "a"].iter().enumerate() {
                        ui.checkbox(&mut ip.channels[k], *name);
                    }
                });
                crate::guide_ui::checkbox(ui, &mut ip.unpremult, "(un)premult by alpha");
                crate::sections::band(ui, "Mix");
                let r = ui.add(egui::Slider::new(&mut ip.mix, 0.0..=1.0).text("mix"));
                slider_reset(r, ui, &mut ip.mix, 1.0);
                crate::guide_ui::checkbox(ui, &mut ip.mask_invert, "invert mask");
            }
            NodeKind::Saturation(sp) => {
                crate::sections::band(ui, "Saturation");
                knob(ui, &mut sp.saturation, 0.0..=2.0, "saturation", 1.0);
                ui.horizontal(|ui| {
                    crate::guide_ui::label(ui, "luminance");
                    crate::combo::show(ui, egui::ComboBox::from_id_salt("saturation_luma").selected_text(sp.luma.name()), |ui| {
                        for l in adam_engine::SaturationLuma::ALL {
                            crate::combo::value(ui, &mut sp.luma, l, l.name());
                        }
                    });
                });
                crate::sections::band(ui, "Mix");
                knob(ui, &mut sp.mix, 0.0..=1.0, "mix", 1.0);
                crate::guide_ui::checkbox(ui, &mut sp.mask_invert, "invert mask");
            }
            NodeKind::LayerBlend(lp) => {
                // LayerBlend: a layer (A) onto what is below (B), as a layer-based editor blends
                let modes = adam_engine::LAYER_BLEND_MODES;
                ui.horizontal(|ui| {
                    crate::guide_ui::label(ui, "mode");
                    crate::combo::show(ui, egui::ComboBox::from_id_salt("layer_blend_mode").selected_text(modes.get(lp.mode as usize).copied().unwrap_or("Normal")), |ui| {
                        for (k, m) in modes.iter().enumerate() {
                            crate::combo::value(ui, &mut lp.mode, k as u32, *m);
                        }
                    });
                });
                knob(ui, &mut lp.opacity, 0.0..=1.0, "opacity", 1.0);
                ui.horizontal(|ui| {
                    crate::guide_ui::label(ui, "blend on");
                    let names = ["linear values", "sRGB-encoded values", "gamma-encoded values"];
                    crate::combo::show(ui, egui::ComboBox::from_id_salt("layer_blend_space").selected_text(names.get(lp.perceptual as usize).copied().unwrap_or(names[0])), |ui| {
                        for (k, m) in names.iter().enumerate() {
                            crate::combo::value(ui, &mut lp.perceptual, k as u32, *m);
                        }
                    });
                });
                if lp.perceptual == 2 {
                    knob(ui, &mut lp.gamma, 1.0..=3.0, "gamma", 2.2);
                }
                ui.horizontal(|ui| {
                    crate::guide_ui::label(ui, "primaries");
                    let prims = adam_engine::LAYER_BLEND_PRIMARIES;
                    crate::combo::show(ui, egui::ComboBox::from_id_salt("layer_blend_primaries").selected_text(prims.get(lp.primaries as usize).copied().unwrap_or(prims[0])), |ui| {
                        for (k, m) in prims.iter().enumerate() {
                            crate::combo::value(ui, &mut lp.primaries, k as u32, *m);
                        }
                    });
                });
                knob(ui, &mut lp.mask_density, 0.0..=1.0, "mask density", 1.0);
                crate::guide_ui::checkbox(ui, &mut lp.mask_invert, "invert mask");
            }
            NodeKind::PhotoAdjust(ap) => {
                // PhotoAdjust: a retoucher's adjustment; its settings are edited in the layer-based editor
                ui.label(format!("{}", adam_engine::PHOTO_ADJUSTMENTS.get(ap.kind as usize).copied().unwrap_or("Adjustment")));
                knob(ui, &mut ap.mix, 0.0..=1.0, "mix", 1.0);
                crate::guide_ui::checkbox(ui, &mut ap.mask_invert, "invert mask");
            }
            NodeKind::HueShift(hp) => {
                // HueShift: usual settings, in the usual order
                let color_row = |ui: &mut egui::Ui, label: &'static str, c: &mut [f32; 3]| {
                    ui.horizontal(|ui| {
                        ui.label(t(label));
                        crate::color_picker::rgb_button(ui, c);
                        for v in c.iter_mut() {
                            crate::numfield::add(ui, egui::DragValue::new(v).speed(0.005).max_decimals(4));
                        }
                    });
                };
                crate::sections::band(ui, "Input");
                ui.horizontal(|ui| {
                    crate::guide_ui::label(ui, "channels");
                    for (k, name) in ["r", "g", "b"].iter().enumerate() {
                        ui.checkbox(&mut hp.channels[k], *name);
                    }
                });
                color_row(ui, "input graypoint", &mut hp.ingray);
                color_row(ui, "output graypoint", &mut hp.outgray);
                crate::sections::band(ui, "Saturation & hue");
                knob(ui, &mut hp.saturation, 0.0..=4.0, t("overall saturation"), 1.0);
                color_row(ui, "color axis", &mut hp.color);
                knob(ui, &mut hp.color_saturation, 0.0..=4.0, t("saturation along axis"), 1.0);
                knob(ui, &mut hp.hue_rotation, -180.0..=180.0, t("hue rotation"), 0.0);
                knob(ui, &mut hp.brightness, 0.0..=4.0, t("brightness"), 1.0);
                crate::sections::band(ui, "Mix");
                crate::guide_ui::checkbox(ui, &mut hp.unpremult, "(un)premult by alpha");
                knob(ui, &mut hp.mix, 0.0..=1.0, "mix", 1.0);
                crate::guide_ui::checkbox(ui, &mut hp.mask_invert, "invert mask");
            }
            NodeKind::Noise(np) => {
                crate::sections::band(ui, "Noise");
                // Noise settings
                ui.horizontal(|ui| {
                    crate::guide_ui::label(ui, "noise");
                    let cur = adam_engine::NOISE_TYPES[(np.kind as usize).min(adam_engine::NOISE_TYPES.len() - 1)];
                    crate::combo::show(ui, egui::ComboBox::from_id_salt("noise_type").selected_text(cur).height(500.0), |ui| {
                        for (k, name) in adam_engine::NOISE_TYPES.iter().enumerate() {
                            crate::combo::value(ui, &mut np.kind, k as u32, *name);
                        }
                    });
                    crate::guide_ui::label(ui, "seed");
                    crate::numfield::add(ui, egui::DragValue::new(&mut np.seed).speed(1.0));
                });
                knob(ui, &mut np.scale, 1.0..=2000.0, t("global scale (px)"), 200.0);
                ui.horizontal(|ui| {
                    crate::guide_ui::label(ui, "relative scale");
                    for v in np.rel_scale.iter_mut() {
                        crate::numfield::add(ui, egui::DragValue::new(v).speed(0.01).range(0.001..=100.0).max_decimals(3));
                    }
                });
                knob(ui, &mut np.octaves, 0.0..=20.0, t("octaves"), 5.0);
                knob(ui, &mut np.lacunarity, 1.01..=4.0, t("lacunarity"), 2.0);
                knob(ui, &mut np.gain, 0.0..=1.0, t("gain"), 0.5);
                crate::guide_ui::checkbox(ui, &mut np.absolute, "absolute");
                crate::sections::band(ui, "Look");
                knob(ui, &mut np.low_clip, 0.0..=1.0, t("low clip"), 0.0);
                knob(ui, &mut np.high_clip, 0.0..=1.0, t("high clip"), 1.0);
                knob(ui, &mut np.brightness, -1.0..=1.0, t("brightness"), 0.0);
                knob(ui, &mut np.contrast, -1.0..=1.0, t("contrast"), 0.0);
                ui.horizontal(|ui| {
                    crate::guide_ui::label(ui, "colour 1");
                    crate::color_picker::rgba_button(ui, &mut np.color1);
                    crate::guide_ui::label(ui, "colour 2");
                    crate::color_picker::rgba_button(ui, &mut np.color2);
                    if ui.button("↔").on_hover_text(t("swap the colours")).clicked() {
                        std::mem::swap(&mut np.color1, &mut np.color2);
                    }
                });
                crate::sections::band(ui, "Motion");
                ui.horizontal(|ui| {
                    crate::guide_ui::label(ui, "offset");
                    crate::numfield::add(ui, egui::DragValue::new(&mut np.offset[0]).speed(1.0));
                    crate::numfield::add(ui, egui::DragValue::new(&mut np.offset[1]).speed(1.0));
                });
                knob(ui, &mut np.rotate, -180.0..=180.0, t("rotate"), 0.0);
                knob(ui, &mut np.z, -10.0..=10.0, t("phase (z)"), 0.0);
                knob(ui, &mut np.anim_speed, -5.0..=5.0, t("animation speed"), 0.0);
                ui.horizontal(|ui| {
                    crate::guide_ui::label(ui, "movement (px/s)");
                    crate::numfield::add(ui, egui::DragValue::new(&mut np.movement[0]).speed(1.0));
                    crate::numfield::add(ui, egui::DragValue::new(&mut np.movement[1]).speed(1.0));
                });
                knob(ui, &mut np.detail, 0.0..=4.0, t("detail attenuation"), 1.0);
                crate::sections::band(ui, "Mix");
                knob(ui, &mut np.mix, 0.0..=1.0, "mix", 1.0);
                crate::guide_ui::checkbox(ui, &mut np.mask_invert, "invert mask");
            }
            NodeKind::Ramp(rp) => ramp_panel(ui, rp, &mut self.ramp),
            NodeKind::Flare(fp) => flare_panel(ui, fp, node_size),
            NodeKind::Caustics(cp) => caus_action = caustics_panel(ui, cp, caus_bake.as_ref(), &self.caus_runner),
            NodeKind::DigitalFilm(dp) => dfilm_panel::dfilm_panel(ui, dp),
            NodeKind::Transform(tp) => geo_ui::transform_panel(ui, tp, in_size, node_size),
            NodeKind::GridWarp(gp) => crate::gridwarp_ui::panel(ui, gp, in_size),
            NodeKind::ChromaKeyer(cp) => crate::chromakey_ui::panel(ui, cp, linked),
            NodeKind::Grid(gp) => crate::grid_ui::panel(ui, gp, &layer_names),
            NodeKind::Clamp(cp) => crate::clamp_ui::panel(ui, cp),
            NodeKind::LightMix(lp) => crate::lightmix_ui::props_panel(ui, lp),
            NodeKind::Ocio(op) => crate::ocio_ui::panel(ui, op),
            NodeKind::PhysicalFlare(lp) => crate::physical_flare_ui::panel(ui, lp),
            NodeKind::VectorBlur(vp) => crate::vectorblur_ui::panel(ui, vp, &vec_layers),
            NodeKind::Expression(ep) => expr_to_kernel = crate::expression_ui::panel(ui, ep, &hs_layers[0]),
            NodeKind::Kernel(kp) => crate::kernel_ui::panel(ui, id, kp, &kernel_errors, kernel_has_input),
            NodeKind::Ofx(op) => crate::ofx_ui::panel(ui, id, op, false, ofx_error.as_deref()),
            NodeKind::Addon(op) => crate::ofx_ui::panel(ui, id, op, true, ofx_error.as_deref()),
            NodeKind::Workflow(wp) => {
                if let Some(ctx) = &workflow_ctx {
                    workflow_cmd = crate::workflow_ui::panel(ui, id, wp, ctx);
                }
            }
            NodeKind::LensDistortion(lp) => crate::lens_ui::panel(ui, lp),
            NodeKind::STMap(sp) => crate::stmap_ui::panel(ui, sp, &hs_layers[1]),
            NodeKind::CornerPin(cp) => crate::cornerpin_ui::panel(ui, cp, &mut self.cornerpin, in_size),
            NodeKind::PlanarTracker(pp) => track_cmd = crate::planar_ui::panel(ui, pp, &mut self.planar, cur_frame, track_running, &guide_states),
            NodeKind::CameraTracker(cp) => cam_cmd = crate::camtrack_ui::panel(ui, cp, &mut self.camtrack, cur_frame, in_size, track_running, cam_solving, &mut cam_goto),
            NodeKind::Camera(cp) => crate::geo3d_ui::camera_panel(ui, cp, &mut self.geo3d, cur_frame),
            NodeKind::Card(cp) => crate::geo3d_ui::card_panel(ui, cp),
            NodeKind::Scene => crate::geo3d_ui::scene_panel(ui),
            NodeKind::Render3D(rp) => crate::geo3d_ui::render3d_panel(ui, rp),
            NodeKind::VectorGenerator(vp) => crate::retime_ui::vectorgen_panel(ui, vp),
            NodeKind::Retime(rp) => crate::retime_ui::retime_panel(ui, rp, cur_frame),
            NodeKind::TemporalSmooth(tp) => crate::retime_ui::temporal_smooth_panel(ui, tp, smooth_used),
            NodeKind::TimeOffset { offset } => crate::retime_ui::timeoffset_panel(ui, offset, cur_frame),
            NodeKind::Axis(ap) => crate::geo3d_ui::axis_panel(ui, ap),
            NodeKind::Light(lp) => crate::geo3d_ui::light_panel(ui, lp),
            NodeKind::Project(pp) => crate::geo3d_ui::project_panel(ui, pp, cur_frame),
            NodeKind::ReadGeo(gp) => crate::geo3d_ui::readgeo_panel(ui, gp, &mut self.geo3d, cur_frame, geo_info.clone().unwrap_or(Ok(None)), &mut geo_reload),
            NodeKind::PositionToPoints(pp) => crate::geo3d_ui::points_panel(ui, pp, &hs_layers[0], points_read),
            NodeKind::ScatterPoints(sp) => crate::geo3d_ui::scatter_panel(ui, sp),
            NodeKind::Tracker(tp) => track_cmd = crate::tracker_ui::panel(ui, tp, &mut self.tracker, cur_frame, in_size, track_running, &guide_states),
            NodeKind::Measure(mp) => {
                if let Some(cx) = &measure_ctx {
                    measure_cmd = crate::measure_ui::panel(ui, mp, &mut self.measure, cx);
                }
            }
            NodeKind::AiCryptomatte(ap) => aicrypto_cmd = crate::aicrypto_ui::panel(ui, node.uid, ap, &mut self.aicrypto, cur_frame),
            NodeKind::Matte(mp) => {
                matte_cmd = crate::matte_ui::panel(ui, node.uid, mp, &mut self.matte, cur_frame);
                // touch-ups with the brush, on the current frame
                let n = mp.paint.get(&cur_frame).map_or(0, |v| v.len());
                egui::CollapsingHeader::new(fill(t("Brush touch-up ({} stroke(s))"), &[&n])).id_salt(("matte_brush", id)).open(self.brush.on.then_some(true)).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.toggle_value(&mut self.brush.on, t("🖌 Paint (B)"));
                        let refine = self.matte.refine_brush;
                        if ui.selectable_label(self.brush.add && !refine, t("Add")).clicked() {
                            (self.brush.add, self.matte.refine_brush) = (true, false);
                        }
                        if ui.selectable_label(!self.brush.add && !refine, t("Remove")).clicked() {
                            (self.brush.add, self.matte.refine_brush) = (false, false);
                        }
                        if ui.selectable_label(refine, t("Refine")).on_hover_text(t("Where you paint, the colours decide, as near the model's edge (foliage, hair)")).clicked() {
                            self.matte.refine_brush = true;
                        }
                        ui.add(egui::Label::new(egui::RichText::new("(?)").weak()).sense(egui::Sense::hover())).on_hover_text(t("Shortcuts (mouse over the image): B brush · D add · E remove · R refine · X add / remove\n[ ] size · Shift+[ ] hardness · 1-9, 0 opacity (45 = two digits)\nShift+click straight line · Alt+right-drag size / hardness · Ctrl+Z undo\nMiddle-click: pan · Brush off: clicks pick the object"));
                    });
                    let r = wide_slider(ui, egui::Slider::new(&mut self.brush.size, 2.0..=3000.0).logarithmic(true).text(t("size (px) [ ]")));
                    if slider_double_clicked(ui, &r) {
                        self.brush.size = 120.0;
                    }
                    knob(ui, &mut self.brush.hardness, 0.0..=1.0, t("hardness"), 0.6);
                    knob(ui, &mut self.brush.opacity, 0.05..=1.0, t("opacity"), 1.0);
                    knob(ui, &mut self.brush.flow, 0.01..=1.0, t("flow"), 1.0);
                    ui.horizontal(|ui| {
                        if crate::guide_ui::button_enabled(ui, n > 0, "Undo last (Ctrl+Z)").clicked() {
                            if let Some(v) = mp.paint.get_mut(&cur_frame) {
                                v.pop();
                                if v.is_empty() {
                                    mp.paint.remove(&cur_frame);
                                }
                            }
                        }
                        if crate::guide_ui::button_enabled(ui, n > 0, "Clear all").clicked() {
                            mp.paint.remove(&cur_frame);
                        }
                    });
                });
            }
            NodeKind::Reformat(rp) => geo_ui::reformat_panel(ui, rp, in_size),
            NodeKind::Crop(cp) => geo_ui::crop_panel(ui, cp, in_size),
            NodeKind::CropFactor(cf) => geo_ui::crop_factor_panel(ui, cf, in_size, &mut self.geo.guides),
            NodeKind::Constant(cp) => geo_ui::constant_panel(ui, cp, node_size, &read_formats),
            NodeKind::Erode(ep) => geo_ui::erode_panel(ui, ep),
            NodeKind::Bokeh(bp) => geo_ui::bokeh_panel(ui, bp, &layer_names, bokeh_lens.as_ref().map(|(name, l)| (name.as_str(), l))),
            NodeKind::Raw(rp) => geo_ui::raw_panel(ui, rp, raw_meta.as_deref(), None),
            NodeKind::RampP(rp) => geo_ui::rampp_panel(ui, rp, &layer_names),
            NodeKind::Relight(rp) => geo_ui::relight_panel(ui, rp, &layer_names, relight_cam, relight_seen),
            NodeKind::Mask(mp) => {
                crate::sections::band(ui, "Tool");
                ui.horizontal(|ui| {
                    crate::guide_ui::label(ui, "tool");
                    for (k, name) in [(0u8, t("🪄 Magic wand (W)")), (1, t("✒ Pen (P)")), (2, t("🖌 Brush (B)"))] {
                        if ui.selectable_label(self.mask_tool == k, name).clicked() {
                            self.mask_tool = k;
                            self.brush.on = k == 2;
                        }
                    }
                });
                ui.horizontal(|ui| {
                    crate::guide_ui::label(ui, "select");
                    for (k, name) in [(3u8, t("▭ Rectangle (M)")), (4, t("◯ Ellipse")), (5, t("➰ Lasso"))] {
                        if ui.selectable_label(self.mask_tool == k, name).on_hover_text(t("M: rectangle, Shift+M: next tool")).clicked() {
                            self.mask_tool = k;
                            self.brush.on = false;
                        }
                    }
                });
                if (3..=5).contains(&self.mask_tool) {
                    let n = mp.shapes.iter().filter(|s| is_marquee(s)).count();
                    ui.horizontal(|ui| {
                        ui.weak(fill(t("{} selection shape(s)"), &[&n]));
                        if crate::guide_ui::button_enabled(ui, n > 0, "Deselect").clicked() {
                            mp.shapes.retain(|s| !is_marquee(s));
                        }
                    });
                    ui.weak(t("Drag on the image: new selection · Shift: add · Alt: remove · click: deselect.\nThe shapes are the Mask's (feather, opacity in the pen tool)."));
                }
                if self.mask_tool == 1 {
                    self.roto.bind(id);
                    crate::theme::section(ui, t("Pen (Bézier)"), true, |ui| {
                        ui.horizontal(|ui| {
                            if crate::guide_ui::button(ui, "✏ New shape (V)").clicked() {
                                self.roto.start(&mut mp.shapes);
                            }
                            if self.roto.creating && crate::guide_ui::button(ui, "Close (Enter)").clicked() {
                                self.roto.finish(&mut mp.shapes);
                            }
                        });
                        ui.weak(t("Mouse over the image. V Bézier: click = point, click-drag = tangents,\nclick the first point or Enter = close. Q / Esc: select.\nDrag a point, a tangent (Ctrl = broken tangents) or the inside of a shape.\nCtrl+drag a point: its feather. E: more feather, Shift+E: none (selected point, else the shape).\nZ: rounder, Shift+Z: sharp corner.\nCtrl+Alt+click on the outline: add a point. Del: delete the point or the shape.\nMiddle-click: pan."));
                        let mut remove = None;
                        for (k, sh) in mp.shapes.iter_mut().enumerate() {
                            ui.separator();
                            ui.horizontal(|ui| {
                                if ui.selectable_label(self.roto.shape == Some(k), sh.name.as_str()).clicked() {
                                    self.roto.shape = Some(k);
                                    self.roto.point = None;
                                }
                                ui.checkbox(&mut sh.visible, "visible");
                                ui.selectable_value(&mut sh.subtract, false, t("add"));
                                ui.selectable_value(&mut sh.subtract, true, t("remove"));
                                if !sh.lifetime.alive_at(frame) {
                                    ui.weak(t("(not on this frame)"));
                                }
                                if ui.small_button("🗑").clicked() {
                                    remove = Some(k);
                                }
                            });
                            knob(ui, &mut sh.feather, 0.0..=500.0, "feather (px)", 0.0);
                            knob(ui, &mut sh.opacity, 0.0..=1.0, t("opacity"), 1.0);
                            // frames the shape shows on, like a Roto's
                            ui.horizontal(|ui| {
                                crate::guide_ui::label(ui, "Lasts");
                                crate::roto_ui::lifetime_editor(ui, ("mask_shape_life", id, k), &mut sh.lifetime, frame, false);
                            });
                        }
                        if let Some(k) = remove {
                            mp.shapes.remove(k);
                            self.roto.removed.push((None, k));
                            self.roto.shape = None;
                            self.roto.point = None;
                            self.roto.creating = false;
                        }
                    });
                }
                // a deleted shape takes its keys along (the pen's 🗑, its Close)
                self.roto.take_removed(&mut node.anim, "/kind/Mask/shapes");
                if self.mask_tool == 2 {
                    crate::theme::section(ui, t("Brush"), true, |ui| {
                        ui.horizontal(|ui| {
                            if ui.selectable_label(self.brush.add, t("Add")).clicked() {
                                self.brush.add = true;
                            }
                            if ui.selectable_label(!self.brush.add, t("Remove")).clicked() {
                                self.brush.add = false;
                            }
                            ui.weak(t("X: invert"));
                        });
                        brush_sliders(ui, &mut self.brush);
                        ui.horizontal(|ui| {
                            ui.label(fill(t("{} stroke(s)"), &[&mp.strokes.len()]));
                            if crate::guide_ui::button_enabled(ui, !mp.strokes.is_empty(), "Undo last (Ctrl+Z)").clicked() {
                                mp.strokes.pop();
                            }
                            if crate::guide_ui::button_enabled(ui, !mp.strokes.is_empty(), "Clear all").clicked() {
                                mp.strokes.clear();
                            }
                        });
                        ui.weak(t("Shortcuts (mouse over the image): E remove · X invert · D add\n[ ] size · Shift+[ ] hardness · 1-9, 0 opacity\nShift+click straight line · Alt+right-drag size / hardness · Ctrl+Z undo"));
                    });
                }
                geo_ui::mask_panel(ui, mp, self.mask_tool);
            }
            NodeKind::Texture(tp) => {
                want_tex_usd = texture_panel::texture_panel(ui, tp, &crypto_manifests, has_map, tex_status.clone());
            }
            NodeKind::Decal(dp) => {
                if decal_panel::decal_panel(ui, dp, &crypto_manifests, has_map).is_some() {
                    want_decal_fit = true;
                }
                // piece chosen but not fitted yet: automatic fit
                if !dp.fitted && !dp.selection.is_empty() {
                    want_decal_fit = true;
                }
            }
            NodeKind::Glow(gp) => {
                use adam_engine::{GlowMerge, GlowParams, GLOW_PRESETS};
                let d = GlowParams::default();
                crate::sections::band(ui, "View");
                ui.horizontal(|ui| {
                    crate::guide_ui::label(ui, "view");
                    ui.selectable_value(&mut gp.glow_only, false, t("Result"));
                    ui.selectable_value(&mut gp.glow_only, true, t("Glow only"));
                });
                ui.horizontal(|ui| {
                    ui.label("preset");
                    for name in GLOW_PRESETS {
                        if ui.button(name).clicked() {
                            let keep = (gp.glow_only, gp.mix, gp.mask_invert, gp.merge);
                            **gp = GlowParams::preset(name);
                            (gp.glow_only, gp.mix, gp.mask_invert, gp.merge) = keep;
                        }
                    }
                });
                crate::theme::section(ui, t("Extraction"), true, |ui| {
                    knob(ui, &mut gp.threshold, 0.0..=10.0, "Threshold", d.threshold);
                    knob(ui, &mut gp.knee, 0.0..=1.0, "Knee", d.knee);
                    knob(ui, &mut gp.saturation, 0.0..=2.0, "Glow saturation", d.saturation);
                });
                crate::theme::section(ui, t("Diffusion"), true, |ui| {
                    knob(ui, &mut gp.size, 0.0..=50.0, "Size", d.size);
                    knob(ui, &mut gp.falloff, 0.0..=1.0, "Falloff", d.falloff);
                    let mut oct = gp.octaves as f32;
                    knob(ui, &mut oct, 1.0..=7.0, "Octaves", 7.0);
                    gp.octaves = oct.round().clamp(1.0, 7.0) as u32;
                    knob(ui, &mut gp.intensity, 0.0..=4.0, "Intensity", d.intensity);
                    ui.horizontal(|ui| {
                        ui.label("Tint");
                        egui::widgets::color_picker::color_edit_button_rgb(ui, &mut gp.tint);
                        pipette_button(ui, PIP_GLOW_TINT);
                    });
                    knob(ui, &mut gp.chroma, 0.0..=1.0, "Chroma", d.chroma);
                    ui.horizontal(|ui| {
                        ui.label("Merge");
                        ui.selectable_value(&mut gp.merge, GlowMerge::Plus, "plus");
                        ui.selectable_value(&mut gp.merge, GlowMerge::Screen, "screen");
                        ui.selectable_value(&mut gp.merge, GlowMerge::Hypot, "hypot");
                    });
                });
                crate::theme::section(ui, t("Mask & Mix"), true, |ui| {
                    knob(ui, &mut gp.mix, 0.0..=1.0, "mix", 1.0);
                    crate::guide_ui::checkbox(ui, &mut gp.mask_invert, "invert mask");
                });
            }
            NodeKind::DataMask(dm) => 'dm: {
                use adam_engine::DataShape;
                crate::sections::band(ui, "Data");
                ui.horizontal(|ui| {
                    ui.label("data");
                    crate::combo::show(ui, egui::ComboBox::from_id_salt("dm_layer").selected_text(dm.layer.as_str()), |ui| {
                        for l in &input_layers {
                            crate::combo::value(ui, &mut dm.layer, l.name.clone(), format!("{} [{}]", l.name, l.channels.join(",")));
                        }
                    });
                    crate::guide_ui::label(ui, "shape");
                    ui.selectable_value(&mut dm.shape, DataShape::Sphere, t("sphere"));
                    ui.selectable_value(&mut dm.shape, DataShape::Cube, "cube");
                    ui.selectable_value(&mut dm.shape, DataShape::Gradient, t("gradient"));
                });
                if dm.shape == DataShape::Gradient {
                    use adam_engine::RampInterp;
                    ui.weak(t("In the viewer: Ctrl+click = start (0), Ctrl+Shift+click = end (1), taken on the pass; drag the 0 / 1 markers."));
                    ui.horizontal(|ui| {
                        crate::guide_ui::label(ui, "profile");
                        ui.selectable_value(&mut dm.interp, RampInterp::Linear, t("linear"));
                        ui.selectable_value(&mut dm.interp, RampInterp::Smooth, t("smooth"));
                        ui.selectable_value(&mut dm.interp, RampInterp::Smooth0, t("smooth start"));
                        ui.selectable_value(&mut dm.interp, RampInterp::Smooth1, t("smooth end"));
                    });
                    knob_dec(ui, &mut dm.midpoint, 0.02..=0.98, t("midpoint (50%)"), 0.5, 2);
                    for (label, v) in [(t("start (0)"), &mut dm.pos), (t("end (1)"), &mut dm.end)] {
                        ui.horizontal(|ui| {
                            ui.label(label);
                            for k in 0..3 {
                                crate::numfield::add(ui, egui::DragValue::new(&mut v[k]).speed(0.1).max_decimals(3));
                            }
                        });
                    }
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut dm.alpha_to_rgb, "alpha → rgb");
                        crate::guide_ui::checkbox(ui, &mut dm.invert_mask, "invert mask");
                    });
                    break 'dm;
                }
                crate::sections::band(ui, "Position");
                ui.weak(t("Ctrl+click on the image: position = value of the pass under the cursor"));
                for (k, ax) in ["x", "y", "z"].iter().enumerate() {
                    let v = dm.pos[k];
                    knob(ui, &mut dm.pos[k], -100.0..=100.0, &format!("position {ax}"), v);
                }
                knob(ui, &mut dm.rmin, 0.0..=100.0, t("Min (softness)"), 0.0);
                knob(ui, &mut dm.rmax, 0.0..=100.0, t("Max (radius)"), 1.0);
                knob(ui, &mut dm.threshold, 0.0..=1.0, t("mask threshold"), 1.0);
                crate::sections::band(ui, "Size & rotation");
                for (k, ax) in ["X", "Y", "Z"].iter().enumerate() {
                    knob(ui, &mut dm.size[k], 0.0..=10.0, &fill(t("size {}"), &[ax]), 1.0);
                }
                for (k, ax) in ["X", "Y", "Z"].iter().enumerate() {
                    knob(ui, &mut dm.rotate[k], -360.0..=360.0, &format!("rotation {ax}"), 0.0);
                }
                ui.horizontal(|ui| {
                    ui.checkbox(&mut dm.alpha_to_rgb, "alpha → rgb");
                    crate::guide_ui::checkbox(ui, &mut dm.filter, "edge filter");
                    crate::guide_ui::checkbox(ui, &mut dm.invert_mask, "invert mask");
                });
            }
            NodeKind::Roto { shapes, invert } => {
                self.roto.bind(id);
                // the whole mask turned inside out: everything outside the shapes
                crate::guide_ui::checkbox(ui, invert, "invert mask");
                crate::sections::band(ui, "Shapes");
                ui.horizontal(|ui| {
                    if crate::guide_ui::button(ui, "✏ New shape (V)").clicked() {
                        self.roto.activate(shapes);
                    }
                    if self.roto.creating && crate::guide_ui::button(ui, "Close (Enter)").clicked() {
                        self.roto.finish(shapes);
                    }
                });
                // shape tools, transform, B-spline tension (roto_ui.rs)
                crate::roto_ui::tools_ui(ui, &mut self.roto, shapes, frame);
                ui.weak(t("Mouse over the image. V Bézier: click = point, click-drag = tangents,\nclick the first point or Enter = close. Q / Esc: select.\nDrag a point, a tangent (Ctrl = broken tangents) or the inside of a shape.\nCtrl+drag a point: its feather. E: more feather, Shift+E: none (selected point, else the shape).\nZ: rounder, Shift+Z: sharp corner.\nCtrl+Alt+click on the outline: add a point. Del: delete the point or the shape.\nMiddle-click: pan."));
                let mut remove = None;
                for (k, sh) in shapes.iter_mut().enumerate() {
                    ui.separator();
                    ui.horizontal(|ui| {
                        if ui.selectable_label(self.roto.shape == Some(k), sh.name.as_str()).clicked() {
                            self.roto.shape = Some(k);
                            self.roto.point = None;
                        }
                        ui.checkbox(&mut sh.visible, "visible");
                        ui.selectable_value(&mut sh.subtract, false, t("add"));
                        ui.selectable_value(&mut sh.subtract, true, t("remove"));
                        if !sh.closed {
                            ui.weak(t("(open)"));
                        }
                        if !sh.lifetime.alive_at(frame) {
                            ui.weak(t("(not on this frame)"));
                        }
                        if ui.small_button("🗑").clicked() {
                            remove = Some(k);
                        }
                    });
                    knob(ui, &mut sh.feather, 0.0..=500.0, "feather (px)", 0.0);
                    knob(ui, &mut sh.opacity, 0.0..=1.0, t("opacity"), 1.0);
                    // frames the shape shows on
                    ui.horizontal(|ui| {
                        crate::guide_ui::label(ui, "Lasts");
                        crate::roto_ui::lifetime_editor(ui, ("shape_life", id, k), &mut sh.lifetime, frame, false);
                    });
                }
                if let Some(k) = remove {
                    shapes.remove(k);
                    self.roto.removed.push((None, k));
                    self.roto.shape = None;
                    self.roto.point = None;
                    self.roto.creating = false;
                }
                // a deleted shape takes its keys along (the 🗑 above, the Bézier tool's Close)
                self.roto.take_removed(&mut node.anim, "/kind/Roto/shapes");
            }
            NodeKind::HardShuffle(hp) => crate::hshuffle_ui::panel(ui, hp, &hs_layers[0], &hs_layers[1]),
            NodeKind::Remove(rp) => crate::remove_ui::panel(ui, rp, &input_layers),
            NodeKind::Chromatic(cp) => {
                // GearChromatic settings and defaults, in the same order
                crate::guide_ui::checkbox(ui, &mut cp.enable, "Enable");
                crate::sections::band(ui, "Palette");
                let pals = ["Free (R/G/B)", "Red / Cyan", "Green / Magenta", "Blue / Yellow"];
                ui.horizontal(|ui| {
                    crate::combo::show(ui, egui::ComboBox::from_id_salt("ca_palette").selected_text(pals[(cp.palette as usize).min(3)]), |ui| {
                        for (k, name) in pals.iter().enumerate() {
                            crate::combo::value(ui, &mut cp.palette, k as u8, *name);
                        }
                    });
                    crate::guide_ui::checkbox(ui, &mut cp.invert, "Invert palette");
                });
                crate::sections::band(ui, "Aberration");
                knob(ui, &mut cp.amount, 0.0..=1.0, t("amount"), 0.1);
                knob(ui, &mut cp.angle, -180.0..=180.0, t("angle"), 90.0);
                knob(ui, &mut cp.radial, 0.0..=1.0, t("radial amount"), 1.0);
                knob(ui, &mut cp.center[0], 0.0..=1.0, t("radial center x"), 0.5);
                knob(ui, &mut cp.center[1], 0.0..=1.0, t("radial center y"), 0.5);
                knob(ui, &mut cp.softness, 0.0..=30.0, t("fringe softness"), 0.0);
                knob(ui, &mut cp.saturation, 0.0..=2.0, t("saturation"), 1.0);
                if cp.palette == 0 {
                    ui.label(egui::RichText::new(t("Free mode — per channel")).strong());
                    for (c, name) in ["R", "G", "B"].iter().enumerate() {
                        let def = [1.0, 0.0, -1.0][c];
                        knob(ui, &mut cp.chan_amount[c], -2.0..=2.0, &fill(t("{} amount"), &[name]), def);
                    }
                    for (c, name) in ["R", "G", "B"].iter().enumerate() {
                        knob(ui, &mut cp.chan_angle[c], -180.0..=180.0, &fill(t("{} angle offset"), &[name]), 0.0);
                    }
                }
                crate::sections::band(ui, "Mask & Mix");
                crate::guide_ui::checkbox(ui, &mut cp.mask_invert, "invert mask");
                knob(ui, &mut cp.mix, 0.0..=1.0, "mix", 1.0);
            }
            NodeKind::RotoPaint { strokes } => {
                crate::sections::band(ui, "Paint");
                ui.group(|ui| {
                    ui.toggle_value(&mut self.brush.on, t("🖌 Paint on image"));
                    for row in PaintTool::ALL.chunks(3) {
                        ui.horizontal(|ui| {
                            for &tool in row {
                                if ui.selectable_label(self.brush.tool == tool, t(paint_tools::label(tool))).clicked() {
                                    self.brush.tool = tool;
                                    self.brush.on = true;
                                }
                            }
                        });
                    }
                    match self.brush.tool {
                        PaintTool::Paint => {
                            ui.horizontal(|ui| {
                                crate::guide_ui::label(ui, "color");
                                crate::color_picker::rgb_button_pip(ui, &mut self.brush.color, PIP_PAINT);
                            });
                        }
                        PaintTool::Clone => {
                            ui.label(match self.brush.clone_off {
                                Some(o) => fill(t("Offset: {}, {} — Ctrl + drag to change it"), &[&format!("{:.0}", o[0]), &format!("{:.0}", o[1])]),
                                None => t("Ctrl + drag on the image: from the source to where you paint").into(),
                            });
                        }
                        PaintTool::Reveal => {
                            ui.weak(t("the eraser restores the original image"));
                        }
                        _ => {}
                    }
                    paint_tools::settings_ui(ui, self.brush.tool, &mut self.brush.extras, self.brush.clone_off);
                    brush_sliders(ui, &mut self.brush);
                    // frames the strokes to come show on (a dust fix on one frame must not sit on
                    // every frame); the last stroke's can be changed after the fact
                    ui.horizontal(|ui| {
                        crate::guide_ui::label(ui, "New strokes last");
                        crate::roto_ui::lifetime_editor(ui, ("paint_new_life", id), &mut self.brush.lifetime, frame, true);
                    });
                    if let Some(last) = strokes.last_mut() {
                        ui.horizontal(|ui| {
                            crate::guide_ui::label(ui, "Last stroke lasts");
                            crate::roto_ui::lifetime_editor(ui, ("paint_last_life", id), &mut last.lifetime, frame, false);
                        });
                    }
                    ui.horizontal(|ui| {
                        let n = strokes.len();
                        let alive = strokes.iter().filter(|s| s.lifetime.alive_at(frame)).count();
                        ui.label(if alive == n { fill(t("{} stroke(s)"), &[&n]) } else { fill(t("{} stroke(s), {} on this frame"), &[&n, &alive]) });
                        if crate::guide_ui::button_enabled(ui, !strokes.is_empty(), "Undo last (Ctrl+Z)").clicked() {
                            strokes.pop();
                        }
                        if crate::guide_ui::button_enabled(ui, !strokes.is_empty(), "Clear all").clicked() {
                            strokes.clear();
                        }
                    });
                    ui.weak(t("Shortcuts (mouse over the image): B brush · S clone · E eraser\nCtrl+drag: clone source · [ ] size · Shift+[ ] hardness · 1-9, 0 opacity\nShift+click straight line · Alt+right-drag size / hardness · middle-click: pan"));
                });
            }
            NodeKind::Blur => {
                crate::sections::band(ui, "Blur");
                knob(ui, &mut p[0], 0.0..=300.0, "size", NodeKind::Blur.default_params()[0]);
            }
            NodeKind::Merge => crate::merge_panel::show(ui, p),
            NodeKind::AddMix(ap) => crate::addmix_ui::panel(ui, ap),
            NodeKind::ZMerge(zp) => crate::zmerge_ui::panel(ui, zp, &input_layer_names[0], &input_layer_names[1]),
            NodeKind::Write {
                path,
                format,
                display,
                view,
                extra,
                proj_id,
                cam_id,
                follow_viewer,
                range,
                exr_compression,
                out_space,
                custom_first,
                custom_last,
                skip_existing,
                keep_source,
            } => {
                // sequence or still image (auto: like the upstream Read), or the Write's own range
                let read_seq = write_read_seq;
                let is_seq = match *range {
                    1 | 3 => true,
                    2 => false,
                    _ => read_seq,
                };
                // the explanations go in the (?) marks' tooltips: the panel shows the settings
                let help = |ui: &mut egui::Ui, text: &str| {
                    ui.add(egui::Label::new(egui::RichText::new("(?)").weak()).sense(egui::Sense::hover())).on_hover_text(text);
                };
                // --- file: where it goes, sequence or still ---
                let mut band = 0usize;
                crate::sections::section(ui, "write_file", "File", crate::sections::FILE, &mut band, |ui| {
                    // studio Write presets, when a studio root is set (GEAR_COMP_STUDIO_ROOT)
                    if let (Some(compo), Some(exchange)) = (adam_render::studio_compo(), adam_render::studio_exchange()) {
                        ui.horizontal(|ui| {
                            if crate::guide_ui::button(ui, "COMPO (PNG)").clicked() {
                                *path = compo;
                                *format = "png8".into();
                            }
                            if crate::guide_ui::button(ui, "EXCHANGE (TIFF 16)").clicked() {
                                *path = exchange;
                                *format = "tiff16".into();
                            }
                        });
                    }
                    ui.horizontal(|ui| {
                        crate::guide_ui::label(ui, "file, without extension (#### = frame number)");
                        help(ui, t("Tags: {proj} {cam} (folders of the render path after the studio root, GEAR_COMP_STUDIO_ROOT), {vers} (scene version), {extra}"));
                    });
                    // the extension comes from the format: an extension typed out of habit is removed from the name
                    // (and picks the format) when leaving the field
                    if ui.add(egui::TextEdit::singleline(path).desired_width(f32::INFINITY)).lost_focus() {
                        let (base, ext) = adam_render::strip_image_ext(path);
                        if let Some(ext) = ext {
                            *format = adam_render::format_for_ext(ext, format);
                            *path = base.to_string();
                        }
                    }
                    let resolved = adam_render::write_output_path(path, format, write_read_file.as_deref(), &self.engine.scene_name, extra, *proj_id, *cam_id, is_seq);
                    ui.horizontal(|ui| {
                        if crate::guide_ui::button(ui, "📁 Open the folder").on_hover_text(t("Opens the output folder in the Explorer (the file selected if it exists)")).clicked() {
                            open_in_explorer(&resolved);
                        }
                        if crate::guide_ui::button(ui, "Read back output").on_hover_text(t("A Read node of this output beside the Write (the frames written so far), to check or reuse the render. Nothing is created while no frame is on disk.")).clicked() {
                            want_read_back = true;
                        }
                        ui.add(egui::Label::new(egui::RichText::new(fill(t("→ {}"), &[&resolved])).weak()).truncate()).on_hover_text(&resolved);
                    });
                    // the studio tags of the path, rarely changed
                    egui::CollapsingHeader::new(t("Studio tags")).default_open(!extra.is_empty()).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            crate::guide_ui::label(ui, "extra folder");
                            ui.add(egui::TextEdit::singleline(extra).desired_width(140.0));
                        });
                        ui.horizontal(|ui| {
                            ui.label("Proj");
                            crate::numfield::add(ui, egui::DragValue::new(proj_id).range(0..=12));
                            ui.label("Cam");
                            crate::numfield::add(ui, egui::DragValue::new(cam_id).range(0..=12));
                        });
                    });
                });
                // --- frames: which ones a render writes, and at what rate (in their own section,
                // the four choices in sight: the Write's own range was hidden in a list) ---
                crate::sections::section(ui, "write_frames", "Frames", crate::sections::RUN, &mut band, |ui| {
                    let auto_label = fill(t("Auto ({})"), &[&if read_seq { t("sequence") } else { t("still frame") }]);
                    let labels = [auto_label, t("Sequence").to_string(), t("Still frame").to_string(), t("Custom range").to_string()];
                    let before = *range;
                    ui.horizontal_wrapped(|ui| {
                        for (k, l) in labels.iter().enumerate() {
                            if ui.selectable_label(*range == k as u8, l.as_str()).clicked() {
                                *range = k as u8;
                            }
                        }
                        help(
                            ui,
                            match *range {
                                3 => t("Custom range: “Render” writes these frames, whatever the in / out points; gear-comp uses them too when it is given no frame list. Without #### in the name, .#### is added."),
                                _ if is_seq => t("Sequence: “Render” writes the whole in / out range, frame by frame (Esc cancels). Without #### in the name, .#### is added."),
                                _ => t("Still frame: “Render” writes the current frame only."),
                            },
                        );
                    });
                    // a range just chosen starts from what a render would cover now
                    if *range == 3 && before != 3 && *custom_first == 0 && *custom_last == 0 {
                        (*custom_first, *custom_last) = write_default_range;
                    }
                    if *range == 3 {
                        ui.horizontal(|ui| {
                            crate::guide_ui::label(ui, "first");
                            crate::numfield::add(ui, egui::DragValue::new(custom_first));
                            crate::guide_ui::label(ui, "last");
                            crate::numfield::add(ui, egui::DragValue::new(custom_last));
                            if custom_last < custom_first {
                                ui.weak(t("(rendered from the lower to the higher)"));
                            }
                        });
                    }
                    // what “Render” writes now (the choice just made shows from the next frame)
                    let (a, b) = match *range {
                        3 => ((*custom_first).min(*custom_last), (*custom_first).max(*custom_last)),
                        _ => (write_frames.0, write_frames.1),
                    };
                    ui.weak(if *range == 2 || (*range == 0 && !is_seq) || a == b {
                        fill(t("Render writes frame {}"), &[&a])
                    } else {
                        fill(t("Render writes frames {} to {} ({} frames)"), &[&a, &b, &(b - a + 1)])
                    });
                    ui.horizontal(|ui| {
                        crate::guide_ui::label(ui, "frame rate");
                        crate::numfield::add(ui, egui::DragValue::new(&mut write_fps).range(1.0..=240.0).speed(0.1).max_decimals(3).suffix(" fps"));
                        help(ui, t("The scene's frame rate, the timeline's too: a video clip is encoded at it, EXR and DPX files carry it. An EXR read upstream that has its own rate passes that one on."));
                    });
                    ui.horizontal(|ui| {
                        crate::guide_ui::checkbox(ui, skip_existing, "skip frames already on disk");
                        help(ui, t("A frame whose file is already there (and not empty) is left as it is: a stopped render resumes where it was, in the interface, in the background or on the farm. A video clip is skipped as a whole."));
                    });
                });
                // --- format and its own options ---
                crate::sections::section(ui, "write_format", "Format", crate::sections::FORMAT, &mut band, |ui| {
                    ui.horizontal(|ui| {
                        crate::guide_ui::label(ui, "format");
                        crate::combo::show(ui, egui::ComboBox::from_id_salt("w_fmt").selected_text(adam_render::format_label(format)), |ui| {
                            // images (a file per frame), then videos (a clip for the whole range)
                            for f in adam_render::FORMATS.into_iter().filter(|f| !adam_render::is_video_format(f)) {
                                crate::combo::value(ui, format, f.to_string(), f);
                            }
                            ui.separator();
                            for f in adam_render::FORMATS.into_iter().filter(|f| adam_render::is_video_format(f)) {
                                crate::combo::value(ui, format, f.to_string(), adam_render::format_label(f));
                            }
                        });
                        ui.weak(fill(t("(extension .{})"), &[&adam_render::format_ext(format)]));
                        if format.starts_with("dpx") {
                            help(ui, t("DPX 10-bit RGB (no alpha: the image over black); time code and frame rate from the EXR read upstream."));
                        } else if format.starts_with("jp") {
                            help(ui, t("JPEG 8-bit, quality 95 (no alpha: the image over black)."));
                        } else if adam_video::preset(format).is_some() {
                            help(ui, t("Video: one file for the whole range, frames in order, no frame number in its name. The display / view below (or the output colourspace) is applied, then the image is encoded in YCbCr (video range) and tagged with that display's colours."));
                        }
                    });
                    if format.starts_with("exr") {
                        ui.horizontal(|ui| {
                            crate::guide_ui::label(ui, "EXR compression");
                            let cur = if exr_compression.is_empty() { "zip1".to_string() } else { exr_compression.clone() };
                            crate::combo::show(ui, egui::ComboBox::from_id_salt("w_exrc").selected_text(cur), |ui| {
                                for c in adam_render::EXR_COMPRESSIONS {
                                    // zip1, the default, is stored as "" (scenes from before the setting)
                                    crate::combo::value(ui, exr_compression, if c == "zip1" { String::new() } else { c.to_string() }, c);
                                }
                            });
                            help(ui, t("Lossless: none, rle, zip1, zip16, piz (and pxr24 in 16 bits). Lossy: b44, b44a, dwaa, dwab, pxr24 in 32 bits. The text metadata, time code and frame rate of the EXR read upstream are kept."));
                        });
                    } else if let Some(preset) = adam_video::preset(format) {
                        ui.horizontal(|ui| {
                            ui.weak(if preset.has_alpha() { t("Alpha kept (straight).") } else { t("No alpha: the image over black.") });
                            if preset.codec == adam_video::VideoCodec::H264 {
                                help(ui, t("H.264 for review: the first encoder this machine has among NVIDIA NVENC, Apple VideoToolbox, AMD AMF, Intel Quick Sync, Windows Media Foundation and OpenH264."));
                            }
                        });
                        // what blocks a render stays in sight
                        if let Err(e) = adam_video::preset_available(preset) {
                            ui.colored_label(crate::theme::error(), fill(t("Not available on this machine: {}"), &[&e]));
                        }
                        ui.weak(t("Farm: render a video Write in one task (it cannot be split into chunks)."));
                    }
                    // the original file's samples written back where nothing was changed
                    ui.horizontal(|ui| {
                        crate::guide_ui::checkbox(ui, keep_source, "keep source where mask is 0");
                        help(ui, t("Where the mask input is exactly 0, the file of the Read on the source input is written back with its own samples, bit for bit (the image is computed in half float: a 16-bit plate written again is otherwise a few levels off). Elsewhere the computed image, soft mask edges included. PNG 8 / 16-bit and TIFF 16-bit outputs, the source of the same size, bit depth and RGBA channels; give the Write the encoding the Read decodes (sRGB (texture) for an sRGB plate)."));
                    });
                    if *keep_source {
                        if adam_render::keep_source::keep_depth(format).is_none() {
                            ui.colored_label(crate::theme::error(), t("Keep source: integer outputs only (PNG 8 / 16-bit, TIFF 16-bit)"));
                        } else {
                            ui.weak(t("Connect the source input (the Read of the original file) and the mask input (what changed)."));
                        }
                    }
                });
                // --- colour: the display transform, or an exact colourspace, one or the other ---
                crate::sections::section(ui, "write_colour", "Color space", crate::sections::COLOUR, &mut band, |ui| {
                    let mut exact = !out_space.is_empty();
                    ui.horizontal(|ui| {
                        if crate::theme::radio_value(ui, &mut exact, false, t("Display / view")).changed() {
                            out_space.clear();
                        }
                        // an OCIO role every config has, until a colourspace is chosen
                        if crate::theme::radio_value(ui, &mut exact, true, t("Output colourspace")).changed() && out_space.is_empty() {
                            *out_space = "scene_linear".into();
                        }
                        help(ui, t("The scene-linear image converted exactly into this colour space (unpremultiplied around the conversion), for log or linear deliveries. When set, the display transform below is not applied."));
                    });
                    if exact {
                        crate::ocio_ui::colorspace_combo(ui, "w_space", out_space, crate::ocio_ui::config_info().as_deref(), true);
                    } else {
                        ui.checkbox(follow_viewer, t("export what the viewer shows (its display / view)"));
                        ui.add_enabled_ui(!*follow_viewer, |ui| {
                            let before = display.clone();
                            let disp_label = if display.is_empty() { t("linear (raw)").to_string() } else { display.clone() };
                            crate::combo::show(ui, egui::ComboBox::from_id_salt("w_disp").selected_text(disp_label), |ui| {
                                crate::combo::value(ui, display, String::new(), t("linear (raw)"));
                                ui.separator();
                                // "texture" encodings with embedded ICC profile (PNG / TIFF)
                                for enc in [adam_render::icc::ADOBE_RGB, adam_render::icc::SRGB_TEXTURE] {
                                    crate::combo::value(ui, display, enc.to_string(), enc).on_hover_text(t("Texture encoding (no view transform), ICC profile embedded in PNG / TIFF"));
                                }
                                ui.separator();
                                for (d, _) in &ocio_displays {
                                    crate::combo::value(ui, display, d.clone(), d);
                                }
                            });
                            if !display.is_empty() && !adam_render::icc::is_texture_encoding(display) {
                                let views = ocio_displays.iter().find(|(d, _)| d == display).map(|(_, v)| v.clone()).unwrap_or_default();
                                if view.is_empty() || before != *display && !views.contains(view) {
                                    *view = views.first().cloned().unwrap_or_default();
                                }
                                crate::combo::show(ui, egui::ComboBox::from_id_salt("w_view").selected_text(view.as_str()), |ui| {
                                    for v in &views {
                                        crate::combo::value(ui, view, v.clone(), v);
                                    }
                                });
                            }
                        });
                    }
                });
                // --- render: the action, full width under the settings ---
                let label = if is_seq { t("Render the sequence") } else { t("Render the frame") };
                let r = ui.add_sized([ui.available_width(), 30.0], egui::Button::new(egui::RichText::new(label).strong()));
                // assistants click it as "Render", like before
                crate::guide_ui::mark(ui.ctx(), ui.layer_id(), t("Render"), r.rect);
                crate::guide_ui::mark(ui.ctx(), ui.layer_id(), label, r.rect);
                if r.clicked() {
                    want_render = true;
                }
            }
            NodeKind::Cryptomatte { layer, selection, matte_only, preview, strokes, edge_colours } => {
                let help = |ui: &mut egui::Ui, text: &str| {
                    ui.add(egui::Label::new(egui::RichText::new("(?)").weak()).sense(egui::Sense::hover())).on_hover_text(text);
                };
                crate::sections::band(ui, "Layer");
                // --- 1. which Cryptomatte of the render: objects, materials, assets ---
                ui.horizontal_wrapped(|ui| {
                    ui.strong(t("Cryptomatte"));
                    if crypto_manifests.is_empty() {
                        ui.weak(t("none in the input: connect a render that has some"));
                    } else if crypto_manifests.len() <= 4 {
                        for m in &crypto_manifests {
                            let short = m.layer.strip_prefix("Crypto").or_else(|| m.layer.strip_prefix("crypto_")).filter(|s| !s.is_empty()).unwrap_or(&m.layer);
                            let r = ui.selectable_label(*layer == m.layer, short).on_hover_text(fill(t("{} ({} objects)"), &[&m.layer, &m.entries.len()]));
                            if r.clicked() {
                                *layer = m.layer.clone();
                            }
                        }
                    } else {
                        crate::combo::show(ui, egui::ComboBox::from_id_salt("crypto_layer").selected_text(layer.as_str()), |ui| {
                            for m in &crypto_manifests {
                                crate::combo::value(ui, layer, m.layer.clone(), format!("{} ({})", m.layer, m.entries.len()));
                            }
                        });
                    }
                });
                crate::sections::band(ui, "Pick");
                // --- 2. pick in the image ---
                ui.horizontal_wrapped(|ui| {
                    let r = ui.add_sized([ui.available_width().min(220.0), 28.0], egui::Button::new(egui::RichText::new(t("🎯 Pick in the viewer")).strong()).selected(self.crypto_pick));
                    crate::guide_ui::mark_response(ui, t("Pick in the viewer"), &r);
                    if r.clicked() {
                        self.crypto_pick = !self.crypto_pick;
                        if self.crypto_pick {
                            self.brush.on = false;
                            self.crypto_pick_show = true;
                        }
                    }
                    ui.weak(if self.crypto_pick { t("click an object: adds it, again: removes it") } else { t("or Ctrl+click in the viewer") });
                });
                crate::sections::band(ui, "Selection");
                // --- 3. what is selected ---
                let manifest = crypto_manifests.iter().find(|m| m.layer == *layer);
                let picked = manifest.map(|m| adam_engine::crypto_select(&m.entries, selection)).unwrap_or_default();
                ui.horizontal(|ui| {
                    match manifest {
                        Some(m) => {
                            let names: Vec<&str> = picked.iter().take(40).map(|&k| m.entries[k].0.as_str()).collect();
                            let more = if picked.len() > names.len() { format!("\n… (+{})", picked.len() - names.len()) } else { String::new() };
                            let resp = ui.label(fill(t("{} object(s) selected out of {}"), &[&picked.len(), &m.entries.len()]));
                            if !names.is_empty() {
                                resp.on_hover_text(names.join("\n") + &more);
                            }
                        }
                        None => {
                            ui.label(fill(t("{} entry(ies)"), &[&selection.len()]));
                        }
                    }
                    if crate::guide_ui::button_enabled(ui, !selection.is_empty(), "Clear").clicked() {
                        selection.clear();
                    }
                });
                if picked.len() > CRYPTO_MAX_IDS {
                    ui.colored_label(crate::theme::warn(), t("IDs beyond the limit are ignored"));
                }
                // each entry: a tag, × removes it ("-name" entries are exclusions)
                let mut drop: Option<usize> = None;
                ui.horizontal_wrapped(|ui| {
                    for (k, e) in selection.iter().enumerate() {
                        let short = e.rsplit('/').next().filter(|s| !s.is_empty()).unwrap_or(e);
                        if ui.small_button(format!("{short}  ×")).on_hover_text(e.as_str()).clicked() {
                            drop = Some(k);
                        }
                    }
                });
                if let Some(k) = drop {
                    selection.remove(k);
                }
                // patterns: one entry per line, wildcards * and ?, "-pattern" removes
                egui::CollapsingHeader::new(t("Patterns (* any text, ? one character, -name removes)")).id_salt(("crypto_patterns", id)).default_open(true).show(ui, |ui| {
                    let text_id = egui::Id::new(("crypto_text", id));
                    let mut text = ui.data(|d| d.get_temp::<String>(text_id)).filter(|t| adam_engine::crypto_patterns(t) == *selection).unwrap_or_else(|| selection.join("\n"));
                    let r = ui.add(egui::TextEdit::multiline(&mut text).desired_rows(4).desired_width(f32::INFINITY).code_editor().hint_text("/ROOT/car/body*"));
                    if r.changed() {
                        *selection = adam_engine::crypto_patterns(&text);
                    }
                    ui.data_mut(|d| d.insert_temp(text_id, text));
                });
                crate::sections::band(ui, "Output");
                // --- 4. what the node outputs ---
                ui.horizontal(|ui| {
                    crate::guide_ui::label(ui, "View");
                    for (on, (p, m), name, tip) in [
                        (*preview, (true, *matte_only), "Preview", "preview: objects in color, selection in yellow"),
                        (!*preview && *matte_only, (false, true), "Matte", "the matte alone, in rgb and alpha"),
                        (!*preview && !*matte_only, (false, false), "Image + alpha", "matte only (otherwise rgb + alpha = matte)"),
                    ] {
                        if ui.selectable_label(on, t(name)).on_hover_text(t(tip)).clicked() {
                            *preview = p;
                            *matte_only = m;
                        }
                    }
                });
                // image + alpha: the picked objects' own colour in their soft edges
                if !*preview && !*matte_only {
                    let has = crypto_edges.iter().any(|b| b == layer);
                    let r = ui.add_enabled(has, egui::Checkbox::new(edge_colours, t("Edge colours")));
                    r.on_hover_text(t("Hair, leaves…: the picked objects keep their own colour in their soft edges, without the background seen through them."))
                        .on_disabled_hover_text(t("Comes with an Auto Cryptomatte analysed with HD edges."));
                }
                crate::sections::band(ui, "Touch-ups");
                // --- 5. touch-ups: brush, the mask input ---
                egui::CollapsingHeader::new(fill(t("Brush touch-up ({} stroke(s))"), &[&strokes.len()])).id_salt(("crypto_brush", id)).open(self.brush.on.then_some(true)).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if ui.toggle_value(&mut self.brush.on, t("🖌 Paint mask (B)")).changed() && self.brush.on {
                            self.crypto_pick = false;
                        }
                        if ui.selectable_label(self.brush.add, t("Add")).clicked() {
                            self.brush.add = true;
                        }
                        if ui.selectable_label(!self.brush.add, t("Remove")).clicked() {
                            self.brush.add = false;
                        }
                        help(ui, t("Shortcuts (mouse over the image): B brush · E remove · X invert · D add\n[ ] size · Shift+[ ] hardness · 1-9, 0 opacity (45 = two digits)\nShift+click straight line · Alt+right-drag size / hardness · Ctrl+Z undo\nMiddle-click: pan · Ctrl+click: Cryptomatte eyedropper"));
                    });
                    let r = wide_slider(ui, egui::Slider::new(&mut self.brush.size, 2.0..=3000.0).logarithmic(true).text(t("size (px) [ ]")));
                    if slider_double_clicked(ui, &r) {
                        self.brush.size = 120.0;
                    }
                    knob(ui, &mut self.brush.hardness, 0.0..=1.0, t("hardness"), 0.6);
                    knob(ui, &mut self.brush.opacity, 0.05..=1.0, t("opacity"), 1.0);
                    knob(ui, &mut self.brush.flow, 0.01..=1.0, t("flow"), 1.0);
                    ui.horizontal(|ui| {
                        if crate::guide_ui::button_enabled(ui, !strokes.is_empty(), "Undo last (Ctrl+Z)").clicked() {
                            strokes.pop();
                        }
                        if crate::guide_ui::button_enabled(ui, !strokes.is_empty(), "Clear all").clicked() {
                            strokes.clear();
                        }
                    });
                });
                egui::CollapsingHeader::new(if has_map { t("Mask input (connected)") } else { t("Mask input") }).id_salt(("crypto_mask_in", id)).default_open(has_map).show(ui, |ui| {
                    let mode = &mut p[adam_engine::MASK_MODE];
                    ui.horizontal(|ui| {
                        for (k, name) in ["add", "subtract", "intersect"].iter().enumerate() {
                            if ui.selectable_label((*mode as usize) == k, t(*name)).clicked() {
                                *mode = k as f32;
                            }
                        }
                    });
                    ui.weak(match *mode as usize {
                        1 => t("result = connected mask − this node"),
                        2 => t("result = connected mask × this node"),
                        _ => t("result = connected mask + this node"),
                    });
                    if !mask_choices.is_empty() {
                        let cur = &node.mask_ch;
                        let cur_label = mask_choices
                            .iter()
                            .find(|(l, c, _)| (l.is_empty() && (cur.layer.is_empty() || cur.layer == adam_engine::RGBA) || *l == cur.layer) && *c == cur.channel)
                            .map(|x| x.2.clone())
                            .unwrap_or_else(|| format!("{}.{}", if cur.layer.is_empty() { "rgba" } else { &cur.layer }, cur.channel));
                        ui.horizontal(|ui| {
                            crate::sections::label(ui, "mask channel");
                            crate::combo::show(ui, egui::ComboBox::from_id_salt(("mask_ch", id)).selected_text(cur_label).height(400.0), |ui| {
                                for (l, c, label) in &mask_choices {
                                    let on = node.mask_ch.layer == *l && node.mask_ch.channel == *c;
                                    if crate::combo::label(ui, on, label.as_str()) {
                                        node.mask_ch = adam_engine::MaskChannel { layer: l.clone(), channel: *c };
                                    }
                                }
                            });
                        });
                    }
                });
            }
            NodeKind::Premult(pp) => crate::utility_ui::premult_panel(ui, pp, false),
            NodeKind::Unpremult(pp) => crate::utility_ui::premult_panel(ui, pp, true),
            NodeKind::Switch(sp) => crate::utility_ui::switch_panel(ui, sp, &node.inputs),
            NodeKind::Dissolve(dp) => crate::utility_ui::dissolve_panel(ui, dp),
            NodeKind::FrameHold(fp) => crate::utility_ui::framehold_panel(ui, fp, cur_frame, input_range),
            NodeKind::FrameRange(rp) => crate::utility_ui::framerange_panel(ui, rp, cur_frame, input_range),
            NodeKind::Keyer(kp) => crate::utility_ui::keyer_panel(ui, kp),
            NodeKind::Sharpen(sp) => crate::utility_ui::sharpen_panel(ui, sp),
            NodeKind::Median(mp) => crate::utility_ui::median_panel(ui, mp),
            NodeKind::DiskCache(dp) => {
                if let Some(c) = &disk_cache_ctx {
                    disk_cache_cmd = crate::disk_cache_ui::panel(ui, dp, c);
                }
            }
            NodeKind::Text(tp) => crate::text_ui::panel(ui, tp, text_preview.as_deref()),
            NodeKind::JoinViews(jp) => crate::stereo_ui::joinviews_panel(ui, jp),
            NodeKind::OneView(op) => crate::stereo_ui::oneview_panel(ui, op, &scene_views),
            NodeKind::ShuffleViews(sp) => crate::stereo_ui::shuffleviews_panel(ui, sp, &scene_views),
        }
        // the last band of grey of the panel
        crate::sections::end_bands(ui);
        // Expression → Kernel: the same node (wires, name), its mix keys moved to the Kernel's
        if let Some(kp) = expr_to_kernel {
            node.kind = NodeKind::Kernel(kp);
            node.anim = std::mem::take(&mut node.anim).into_iter().filter_map(|(p, c)| p.strip_prefix("/kind/Expression/").map(|rest| (format!("/kind/Kernel/{rest}"), c)).filter(|(p, _)| p == "/kind/Kernel/mix")).collect();
        }
        // a Kernel's inputs follow its code (A stays A, the mask stays last)
        adam_engine::kernel::sync_node(node);
        // a Write's "keep source" gives it its source and mask inputs
        adam_engine::sync_write_inputs(node);
        if want_recompose {
            self.recompose_request = Some(id);
        }
        if want_exr_camera {
            self.camera_from_read(id);
        }
        if want_light_mix {
            self.request_light_mix();
        }
        if want_space {
            self.apply_read_space(id);
        }
        if want_psd_release {
            // the layers chosen: their thumbnails and the images composed before leave memory
            crate::psd_panel::forget(&read_resolved);
            self.engine.release_unused_images();
        }
        if let Some(v) = want_psd_view {
            if let Err(e) = self.engine.set_psd_view(id, v) {
                let name = self.engine.graph.get(id).map(|n| n.name.clone()).unwrap_or_default();
                self.message = fill(t("{}: {}"), &[&name, &e]);
            }
        }
        if want_ocio_in {
            // the node converts: the Read gives the pixels as they are in the file
            if let Some(n) = self.engine.graph.get_mut(id) {
                n.kind.set_exr_space("");
            }
            // the same insertion as the assistant's (undo, layout)
            let catalog = crate::graph_ui::agent_catalog(&self.engine);
            let a = serde_json::json!({"type": "OCIOColorSpace", "after": id, "name": "OCIO_input"});
            self.message = match adam_engine::agent::call(&mut self.engine, &catalog, "insert_node", &a) {
                Ok(_) => t("OCIOColorSpace added after the Read: choose the file's colour space in its “in” menu.").to_string(),
                Err(e) => e,
            };
        }
        if let Some(on) = want_seq {
            match self.engine.set_read_sequence(id, on) {
                Ok(p) => {
                    self.read_path_edit = p.clone();
                    self.message = fill(t("Read: {}"), &[&p]);
                }
                Err(e) => self.message = e.to_string(),
            }
        }
        if want_decal_fit {
            self.decal_fit(id);
        }
        if want_tex_usd {
            match self.engine.texture_render_usd(id) {
                Some(usd) => {
                    self.message = fill(t("USD scene: {}"), &[&usd]);
                    if let Some(NodeKind::Texture(tp)) = self.engine.graph.get_mut(id).map(|n| &mut n.kind) {
                        tp.usd = usd;
                    }
                }
                None => self.message = t("The connected render does not name its USD scene (husk:usd_file)").into(),
            }
        }
        if want_reframe {
            // range, offset, rules changed: each Read points to its frame again
            let f = self.engine.graph.frame;
            self.engine.set_frame(f);
        }
        if let Some(p) = want_read_path {
            // the Read keeps its mode: still image ("Sequence" box unchecked) or sequence
            let still = matches!(self.engine.graph.get(id).map(|n| &n.kind), Some(NodeKind::Read { path, .. }) if !path.is_empty() && !adam_engine::is_timeline_read(path));
            // (a RAW it read undeveloped stays so: the Raw node below develops the new one too)
            let was_raw = self.engine.read_raw_meta(id).is_some() && matches!(self.engine.graph.get(id).map(|n| &n.kind), Some(NodeKind::Read { raw: None, .. }));
            match self.engine.read_file_as(std::path::Path::new(&p), !still) {
                Ok((src, keep)) => {
                    // (its frame range and rules stay)
                    if let Some(NodeKind::Read { source, path, .. }) = self.engine.graph.get_mut(id).map(|n| &mut n.kind) {
                        *source = src;
                        *path = keep.clone();
                    }
                    self.engine.settle_raw_read(id, was_raw);
                    // a video or sRGB image: shown as a player shows it
                    self.engine.settle_display_space(id);
                    self.message = fill(t("Read: {}"), &[&keep]);
                }
                Err(e) => self.message = fill(t("{}: {}"), &[&p, &e]),
            }
        }
        if want_render {
            self.render_request = Some(id);
        }
        if want_read_back {
            self.read_back_write(id);
        }
        // the frame rate changed in a Write's panel: the scene's (the timeline shows it too)
        if (write_fps - scene_fps).abs() > 1e-4 {
            self.engine.graph.fps = write_fps;
        }
        if want_reload {
            let n = self.engine.reload_read(id);
            self.changed_reads.remove(&id);
            self.message = fill(t("Reloaded: {} frame(s) changed"), &[&n]);
        }
        if let Some(c) = track_cmd {
            self.track_command(id, c);
        }
        if let Some(c) = cam_cmd {
            self.camtrack_command(id, c);
        }
        if let Some(c) = measure_cmd {
            self.measure_command(id, c);
        }
        if let Some(f) = cam_goto {
            self.goto_frame(f);
        }
        if let Some(c) = workflow_cmd {
            self.workflow_command(id, c);
        }
        if let (Some(c), Some(ctx)) = (disk_cache_cmd, &disk_cache_ctx) {
            self.disk_cache_command(id, c, ctx.range);
        }
        match matte_cmd {
            Some(matte_ui::MatteCmd::Goto(f)) => self.goto_frame(f),
            Some(matte_ui::MatteCmd::RefineEdges) => self.matte.refine_edges(&mut self.engine, id),
            Some(c) => self.matte.command(&mut self.engine, id, c, self.tl_range),
            None => {}
        }
        if let Some(c) = aicrypto_cmd {
            if let Some(n) = self.aicrypto.command(&mut self.engine, id, c, self.tl_range) {
                self.graph_ui.selected = Some(n);
            }
        }
        if geo_reload {
            self.engine.readgeo_forget();
            self.engine.graph.rehash(&self.engine.sources);
        }
        if std::mem::take(&mut self.geo3d.from_render) {
            self.usd_from_render(id);
        }
        if std::mem::take(&mut self.geo3d.from_exr) {
            self.camera_from_exr_ui(id);
        }
        if let Some(pick) = self.geo3d.exr_pick.take() {
            self.camera_exr_pick(id, pick);
        }
        if let Some(a) = caus_action {
            self.caus_act(id, a);
        }
        crate::groups_ui::panel(self, ui, id);
    }

    /// Camera "From EXR…": the camera a render writes in its EXR metadata. The Reads of the graph
    /// whose EXR carries one: one is taken at once, several are listed in the panel; none: an EXR
    /// chosen on disk.
    fn camera_from_exr_ui(&mut self, id: usize) {
        let dir = self.engine.scene_dir();
        let g = &self.engine.graph;
        let reads: Vec<(usize, String)> = g
            .ids()
            .filter(|&r| {
                matches!(g.get(r).map(|n| &n.kind), Some(NodeKind::Read { .. })) && adam_engine::exr_camera::read_has_camera(g, r, dir.as_deref())
            })
            .map(|r| (r, g.get(r).map(|n| n.name.clone()).unwrap_or_default()))
            .collect();
        self.geo3d.exr_choices.clear();
        match reads.len() {
            0 => self.camera_exr_pick(id, None),
            1 => self.camera_exr_pick(id, Some(reads[0].0)),
            n => {
                self.geo3d.message = fill(t("{} renders with a camera: choose one"), &[&n]);
                self.geo3d.exr_choices = reads;
            }
        }
    }

    /// Camera `id` takes the camera of Read `read`'s EXR metadata, or (None) of an EXR chosen on
    /// disk (the whole sequence when it is one frame of one).
    fn camera_exr_pick(&mut self, id: usize, read: Option<usize>) {
        use adam_engine::exr_camera;
        let base = match self.engine.graph.get(id).map(|n| &n.kind) {
            Some(NodeKind::Camera(cp)) => (**cp).clone(),
            _ => return,
        };
        let made = match read {
            Some(r) => {
                exr_camera::camera_of_read(&self.engine.graph, r, self.engine.scene_dir().as_deref(), &base).map(|(src, cam)| (src.written, cam))
            }
            None => {
                let Some(p) = rfd::FileDialog::new().set_title(t("Render with a camera (EXR)")).add_filter("EXR", &any_case(&["exr"])).pick_file()
                else {
                    return;
                };
                let p = p.to_string_lossy().replace('\\', "/");
                let pattern = adam_engine::seq::detect(Path::new(&p)).map(|i| i.pattern).unwrap_or(p);
                exr_camera::camera_from_exr(&pattern, None, 0, &base).map(|cam| (pattern, cam))
            }
        };
        match made {
            Ok((file, cam)) => {
                self.geo3d.message = crate::geo3d_ui::exr_camera_line(&cam.report);
                if let Some(NodeKind::Camera(cp)) = self.engine.graph.get_mut(id).map(|n| &mut n.kind) {
                    exr_camera::apply(cp, &cam, &file);
                }
            }
            Err(e) => self.geo3d.message = e,
        }
    }

    /// Read "Create Camera from metadata": a Camera beside the Read, made from its EXR metadata,
    /// selected.
    fn camera_from_read(&mut self, read: usize) {
        use adam_engine::exr_camera;
        let dir = self.engine.scene_dir();
        match exr_camera::camera_of_read(&self.engine.graph, read, dir.as_deref(), &adam_engine::CameraParams::default()) {
            Ok((src, cam)) => {
                let mut cp = adam_engine::CameraParams::default();
                exr_camera::apply(&mut cp, &cam, &src.written);
                let pos = self.engine.graph.get(read).map(|n| [n.pos[0] + adam_engine::NODE_W + 60.0, n.pos[1]]).unwrap_or_default();
                let c = self.engine.graph.add("Camera1", NodeKind::Camera(Box::new(cp)), vec![None], pos);
                self.graph_ui.selected = Some(c);
                self.graph_ui.selection = [c].into_iter().collect();
                self.message = crate::geo3d_ui::exr_camera_line(&cam.report);
            }
            Err(e) => self.message = e,
        }
    }
    /// ReadGeo / Camera "from the render": the USD scene of the render connected to the
    /// node, else of the Reads of the graph (husk:usd_file). One scene: given at once;
    /// several: listed in the panel.
    fn usd_from_render(&mut self, id: usize) {
        let usd_of = |e: &adam_engine::Engine, n: usize| e.upstream_file(n).and_then(|f| adam_engine::texture::usd_of_render(Path::new(&f)));
        let connected = self.engine.graph.get(id).and_then(|n| n.inputs.first().copied().flatten()).and_then(|n| usd_of(&self.engine, n));
        let mut found: Vec<(String, String)> = Vec::new();
        match connected {
            Some(u) => found.push((u, String::new())),
            None => {
                let reads: Vec<usize> = self.engine.graph.ids().filter(|&i| matches!(self.engine.graph.get(i).map(|n| &n.kind), Some(NodeKind::Read { .. }))).collect();
                for r in reads {
                    let Some(u) = usd_of(&self.engine, r) else { continue };
                    let name = self.engine.graph.get(r).map(|n| n.name.clone()).unwrap_or_default();
                    match found.iter_mut().find(|(f, _)| *f == u) {
                        Some((_, names)) => {
                            names.push_str(", ");
                            names.push_str(&name);
                        }
                        None => found.push((u, name)),
                    }
                }
            }
        }
        self.geo3d.usd_choices.clear();
        match found.len() {
            0 => self.message = t("No render of the graph names its USD scene (husk:usd_file)").into(),
            1 => {
                let usd = found.remove(0).0;
                self.message = fill(t("USD scene: {}"), &[&usd]);
                match self.engine.graph.get_mut(id).map(|n| &mut n.kind) {
                    Some(NodeKind::ReadGeo(gp)) => crate::geo3d_ui::readgeo_set_usd(gp, &mut self.geo3d, usd),
                    Some(NodeKind::Camera(cp)) => crate::geo3d_ui::camera_set_usd(cp, &mut self.geo3d, usd),
                    _ => {}
                }
            }
            n => {
                self.message = fill(t("{} USD scenes in the renders: choose one"), &[&n]);
                self.geo3d.usd_choices = found;
            }
        }
    }

    /// One startup step per frame: the bar advances on screen between two steps.
    fn boot_frame(&mut self, root: &mut egui::Ui) {
        let ctx = root.ctx().clone();
        let Some(mut b) = self.boot.take() else { return };
        background::frame(&ctx);
        trace(&format!("startup: step {} — {}", b.step, b.label));
        // splash screen: borderless window of 1600 × 600 points (smaller on a screen too narrow
        // for it), centered
        if !b.placed {
            if let Some(mon) = ctx.input(|i| i.viewport().monitor_size).filter(|m| m.x > 0.0) {
                let w = splash::SIZE[0].min(mon.x * 0.9).min(mon.y * 0.9 * splash::SIZE[0] / splash::SIZE[1]);
                let size = egui::vec2(w, w * splash::SIZE[1] / splash::SIZE[0]);
                ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(size));
                ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(((mon - size) * 0.5).to_pos2()));
                b.placed = true;
            }
        }
        egui::CentralPanel::default().frame(egui::Frame::NONE).show(root, |ui| b.draw(ui));
        ctx.request_repaint();
        match b.step {
            0 => {
                // the scene (after a lost graphics device: its emergency copy, the scene's path kept)
                self.gpu.recovered = crate::gpu_lost::take_recover();
                // a Gear Photo document given at start: opened as from the menu (untitled, its
                // files taken out), once the window is up
                if b.graph_path.as_deref().is_some_and(crate::sam::is_sam) {
                    self.agent_open = b.graph_path.take();
                }
                // a scene asked for that is not there (a share not connected yet, say): the window
                // starts Untitled, as for an unreadable one, so a Save never writes over the file
                // once it is back
                if let Some(gp) = missing_start_scene(b.graph_path.as_deref(), b.scene_asked).filter(|_| self.gpu.recovered.is_none()) {
                    let name = gp.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                    note!("missing graph {}", gp.display());
                    self.message = fill(t("{} could not be opened: {}"), &[&name, &t("the file does not exist")]);
                    self.graph_path = None;
                    self.engine.scene_name.clear();
                    let _ = STARTUP_ERROR.set(self.message.clone());
                }
                if let Some(gp) = self.gpu.recovered.clone().or_else(|| b.graph_path.clone()).filter(|p| p.exists()) {
                    match adam_engine::Graph::load(&gp) {
                        Ok(g) => {
                            b.reads = g
                                .ids()
                                .filter_map(|i| match g.get(i).map(|n| &n.kind) {
                                    Some(NodeKind::Read { path, .. }) if !path.is_empty() && !adam_engine::is_timeline_read(path) => Some(path.clone()),
                                    _ => None,
                                })
                                .collect();
                            b.reads.sort();
                            b.reads.dedup();
                            self.engine.graph = g;
                            self.engine.new_scene_session();
                            // relative paths of the scene are read from its folder
                            let gp = b.graph_path.clone().unwrap_or(gp);
                            self.engine.scene_name = gp.to_string_lossy().to_string();
                            if std::env::var_os("GEAR_COMP_GRAPH").is_none() && b.graph_path.is_some() {
                                self.prefs.push_recent(&gp);
                            }
                        }
                        Err(e) => {
                            // an unreadable scene is not opened at all: the window starts Untitled,
                            // so a Save never writes an empty scene over the broken file
                            let name = gp.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                            note!("unreadable graph {}: {e}", gp.display());
                            self.message = fill(t("{} could not be opened: {}"), &[&name, &crate::guide_ui::plain_error(&e.to_string())]);
                            b.graph_path = None;
                            // (the window's own path too: it kept the file's, so the title named it and Ctrl+S wrote the
                            // empty scene over it; and the reason stays on the empty viewer, the message line's being gone
                            // in four seconds)
                            self.graph_path = None;
                            self.engine.scene_name.clear();
                            let _ = STARTUP_ERROR.set(self.message.clone());
                        }
                    }
                }
                // the backups left behind, offered once the window is up; after a lost card, the
                // emergency copy opened above is the recovery, this session's backup now (moved
                // under its name, so the recovery note names where it is)
                match self.gpu.recovered.clone() {
                    Some(copy) => self.gpu.recovered = Some(crate::backup::adopt(&copy, b.graph_path.as_deref())),
                    // (not during a capture: the question would be in its images)
                    None if self.launch.capture.is_some() => {}
                    None => self.backup_offers_at_start(b.graph_path.as_deref()),
                }
                b.n_reads = b.reads.len();
                b.step = 1;
                b.progress = 0.1;
                b.label = crate::splash::tr("Opening files…").into();
            }
            1 => {
                // the Read files, one per frame
                if let Some(path) = b.reads.pop() {
                    let name = Path::new(&path).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                    let _ = self.engine.source_for_path(Path::new(&path));
                    let done = b.n_reads - b.reads.len();
                    b.progress = 0.1 + 0.4 * done as f32 / b.n_reads.max(1) as f32;
                    b.label = fill(crate::splash::tr("Opening {}"), &[&name]);
                } else {
                    b.step = 2;
                    b.progress = 0.5;
                    b.label = crate::splash::tr("Preparing the image…").into();
                }
            }
            2 => {
                // files the scene names that are not there: said once in the status bar, as
                // File > Open does, the log keeping each path
                let missing: Vec<String> = self.engine.resolve_reads();
                if !missing.is_empty() {
                    for e in &missing {
                        note!("Read not found: {e}");
                    }
                    let names = crate::opening::missing_names(&missing);
                    self.message = match names.len() {
                        1 => fill(t("One file is missing: {}"), &[&names[0]]),
                        n => fill(t("{} files are missing: {}"), &[&n, &names.join(", ")]),
                    };
                }
                // color spaces forced on Reads of PNG / JPEG / TIFF images
                let reads: Vec<usize> = self.engine.graph.ids().filter(|&i| matches!(self.engine.graph.get(i).map(|n| &n.kind), Some(NodeKind::Read { .. }))).collect();
                for r in reads {
                    if self.engine.graph.get(r).is_some_and(|n| n.params[0] != 0.0) {
                        self.apply_read_space(r);
                    }
                }
                if self.engine.graph.viewed().is_none() {
                    let want = std::env::var("GEAR_COMP_VIEW").unwrap_or_else(|_| "Merge1".into());
                    let v = self.engine.graph.ids().find(|&i| self.engine.graph.get(i).map(|n| n.name == want).unwrap_or(false)).or(self.engine.graph.ids().last());
                    self.engine.graph.set_viewed(v);
                }
                self.graph_ui = GraphUi::new(self.engine.graph.viewed());
                self.snapshot = self.engine.graph.to_ron_string();
                self.saved_snapshot = self.snapshot.clone();
                self.backup.clean(&self.snapshot);
                self.recovered_note();
                // a loop in the file's wires (emptied on reading): said too, those nodes selected
                let said = std::mem::take(&mut self.message);
                self.message = self.loop_notice_taken(Some(said)).unwrap_or_default();
                self.undo.clear();
                self.redo.clear();
                // layers of the still images read by the scene, decoded in advance (disk cache)
                b.preload = self.preload_order((0..self.engine.sources.len()).filter(|&i| self.engine.graph.ids().any(|n| matches!(self.engine.graph.get(n).map(|x| &x.kind), Some(NodeKind::Read { source, path, .. }) if *source == i && !adam_engine::is_timeline_read(path)))).collect());
                b.n_preload = b.preload.len();
                b.step = 3;
            }
            3 => {
                if b.loader.as_ref().is_some_and(|h| !h.is_finished()) {
                    // decoding in its own thread: the screen redraws meanwhile
                    self.boot = Some(b);
                    return;
                }
                if let Some(h) = b.loader.take() {
                    let _ = h.join();
                }
                if let Some(i) = b.preload.pop() {
                    let name = Path::new(&self.engine.sources[i].name).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                    let layers = self.engine.preload_layers(i);
                    if !self.preload_fits(i, &layers, &mut b.preloaded, true) {
                        // beyond the budget: read when first needed
                        self.boot = Some(b);
                        return;
                    }
                    // the thread holds the source itself: the UI keeps running frames meanwhile, which
                    // may open or replace sources (a replaced one is loaded into memory of its own)
                    let src = self.engine.sources[i].clone();
                    b.loader = Some(std::thread::spawn(move || {
                        src.load_layers(&layers);
                        src.build_pyramids(&layers);
                    }));
                    let done = b.n_preload - b.preload.len();
                    b.progress = 0.5 + 0.42 * done as f32 / b.n_preload.max(1) as f32;
                    b.label = fill(crate::splash::tr("Loading layers of {}"), &[&name]);
                } else {
                    b.progress = 0.92;
                    b.label = crate::splash::tr("Preparing the image…").into();
                    b.step = 4;
                }
            }
            4 => {
                // the first frame computed before opening the real window (otherwise it opens
                // fullscreen, black, during the computation)
                if let (Some(n), Some(mon)) = (self.engine.graph.viewed(), ctx.input(|i| i.viewport().monitor_size)) {
                    let (w, h) = self.engine.graph.size(n, &self.engine.sources);
                    let ppp = ctx.pixels_per_point();
                    let (vw, vh) = ((mon.x * ppp * 0.74).max(1.0), (mon.y * ppp * 0.55).max(1.0));
                    let scale = (w as f32 / vw).max(h as f32 / vh);
                    let levels = adam_core::level_count(w, h);
                    let level = (scale.max(1.0).log2().floor() as u32).min(levels - 1);
                    let (lw, lh) = adam_core::level_size(w, h, level);
                    let (gx, gy) = adam_core::tile_grid(lw, lh);
                    let tiles: Vec<adam_core::TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| adam_core::TileCoord { tx, ty })).collect();
                    self.engine.begin_frame();
                    let refs = self.engine.eval(n, RGBA, level, &tiles);
                    self.engine.end_frame();
                    // wait for the graphics card (read back of a tile)
                    let _ = self.engine.read_tiles_half(&refs[..refs.len().min(1)]);
                }
                b.progress = 0.95;
                b.step = 5;
            }
            5 => {
                // the full-resolution grain of the first frame (computed separately), and a minimum
                // display time: the window opens on the complete image
                let busy = self.engine.dfilm_poll();
                let el = b.t0.elapsed().as_secs_f32();
                if busy && el < 90.0 {
                    b.label = crate::splash::tr("Computing film grain…").into();
                    b.progress = (b.progress + 0.002).min(0.99);
                } else if el < splash::min_secs() {
                    b.progress = (0.95 + 0.05 * el / splash::min_secs()).min(1.0);
                } else {
                    b.progress = 1.0;
                    b.step = 6;
                }
            }
            6 => {
                // the main window is ready: the opening image fades out (150 ms), when it was shown
                let f = *b.fade.get_or_insert_with(std::time::Instant::now);
                if !b.seen || f.elapsed().as_secs_f32() >= splash::FADE_SECS {
                    b.step = 7;
                }
            }
            _ => {
                // end: the real window
                // preferences that could not be read at startup (kept aside, or left alone and not saved over): said once
                for n in [prefs::startup_notice(), workspaces_notice()].into_iter().flatten() {
                    self.message = if self.message.is_empty() { n } else { format!("{} {n}", self.message) };
                }
                // GEAR_COMP_SELECT=<name>: node selected at opening (tests)
                if let Ok(name) = std::env::var("GEAR_COMP_SELECT") {
                    if let Some(id) = self.engine.graph.ids().find(|&i| self.engine.graph.get(i).is_some_and(|n| n.name == name)) {
                        self.graph_ui.selected = Some(id);
                        self.graph_ui.selection.clear();
                        self.graph_ui.selection.insert(id);
                    }
                }
                ctx.send_viewport_cmd(egui::ViewportCommand::Decorations(true));
                // GEAR_COMP_TEST_WINDOW=1920x1080: the window at that many pixels, egui at scale 1, instead of
                // maximised (captures to lay over the Gear mock-ups)
                match std::env::var("GEAR_COMP_TEST_WINDOW").ok().and_then(|v| v.split_once('x').and_then(|(w, h)| Some((w.parse::<f32>().ok()?, h.parse::<f32>().ok()?)))) {
                    Some((w, h)) => {
                        let native = ctx.native_pixels_per_point().unwrap_or(1.0);
                        ctx.set_zoom_factor(1.0 / native);
                        ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(w, h) / native));
                    }
                    // behind the others (--background): maximised, it would stand in front of them
                    None if background::behind() => ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(1600.0, 900.0))),
                    None => {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(true));
                        // full screen when it was left that way (F11; GEAR_COMP_TEST_FULLSCREEN: tests)
                        if self.prefs.fullscreen || std::env::var_os("GEAR_COMP_TEST_FULLSCREEN").is_some() {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(true));
                        }
                    }
                }
                self.fit_pending = true;
                // a cache folder that cannot be written: logged now, said once the window is up
                if let Some(w) = prefs::cache_warning(&self.prefs) {
                    adam_core::session_log::line("status", &w);
                    self.cache_note = Some((ctx.input(|i| i.time) + 4.0, w));
                }
                // caches: what nobody used for a month removed
                std::thread::spawn(|| {
                    adam_core::platform::lower_thread_priority();
                    adam_engine::tidy_caches();
                });
                return;
            }
        }
        self.boot = Some(b);
    }

    /// The bars under the nodes computing something (added to the AI
    /// Workflows'): Auto Cryptomatte analysis, tracking, Matte follow, caustics bake, background
    /// renders of a Write.
    fn push_node_progress(&mut self) {
        let mut bars: Vec<(usize, f32, String)> = Vec::new();
        if let Some(p) = self.aicrypto.progress(&self.engine) {
            bars.push(p);
        }
        if let Some(tr) = &self.track_run {
            let span = (tr.limit - tr.start).abs().max(1) as f32;
            let frac = ((tr.run.frame() - tr.start).abs() as f32 / span).clamp(0.0, 1.0);
            let what = if tr.run.is_analysis() { t("Analysing") } else { t("Tracking") };
            bars.push((tr.run.node(), frac, format!("{}  {}%  {}", what, (frac * 100.0) as u32, fill(t("frame {}"), &[&tr.run.frame()]))));
        }
        if let Some((id, frac, frames)) = self.matte.progress(&self.engine) {
            bars.push((id, frac, format!("{}  {}%  {}", t("Matte"), (frac * 100.0) as u32, fill(t("{} frame(s)"), &[&frames]))));
        }
        if let Some(job) = &self.caus_runner.job {
            let (frac, msg) = &self.caus_runner.progress;
            bars.push((job.node, *frac, format!("{}  {}%  {}", t("Caustics"), (frac * 100.0) as u32, msg)));
        }
        for j in self.render_queue.jobs.iter().filter(|j| j.ended.is_none()) {
            let p = j.snapshot();
            if let Some(id) = self.engine.graph.ids().find(|&i| self.engine.graph.get(i).is_some_and(|n| n.name == j.write)) {
                let frac = p.percent.min(100) as f32 / 100.0;
                bars.push((id, frac, format!("{}  {}%  {}", t("Render"), p.percent.min(100), fill(t("{} frame(s)"), &[&p.rendered]))));
            }
        }
        // a node already given a bar (a run of its own) keeps the first one
        for b in bars {
            if !self.graph_ui.ai_progress.iter().any(|(id, _, _)| *id == b.0) {
                self.graph_ui.ai_progress.push(b);
            }
        }
    }

    /// Decal: frame fitted to the chosen piece, map inscribed at its aspect ratio (90 %).
    fn decal_fit(&mut self, id: usize) {
        let fit = self.engine.decal_fit(id);
        let map_size = self.engine.graph.get(id).and_then(|n| n.inputs.get(1).copied().flatten()).map(|m| self.engine.graph.size(m, &self.engine.sources));
        let Some(NodeKind::Decal(dp)) = self.engine.graph.get_mut(id).map(|n| &mut n.kind) else { return };
        // tried once per selection, even without result (otherwise it would retry every frame)
        dp.fitted = true;
        let Some(f) = fit else {
            self.message = t("Decal: no pixel of the part found (check the Cryptomatte layer and the P pass)").into();
            return;
        };
        let aspect = map_size.map(|(w, h)| w as f32 / h.max(1) as f32).unwrap_or(1.0);
        let (ew, eh) = (f.extent[0].max(1e-6), f.extent[1].max(1e-6));
        let (w, h) = if ew / eh > aspect { (eh * 0.9 * aspect, eh * 0.9) } else { (ew * 0.9, ew * 0.9 / aspect) };
        dp.center = f.center;
        dp.axis_u = f.axis_u;
        dp.axis_v = f.axis_v;
        dp.size = [w, h];
        dp.px_per_unit = f.px_per_unit;
        // a piece that emits more than it receives (screen): the decal becomes emissive
        if f.emissive && dp.mode == 0 {
            dp.mode = 1;
            self.message = t("Decal: fitted to the part (emissive part: screen mode)").into();
        } else {
            self.message = t("Decal: fitted to the part").into();
        }
    }

    /// Input color space of an image Read (node setting 0): the Read points to its file decoded
    /// in that space (other Reads of the file keep theirs).
    fn apply_read_space(&mut self, id: usize) {
        let Some(name) = self.engine.graph.get(id).map(|n| n.name.clone()) else { return };
        if let Err(e) = self.engine.reattach_read(id) {
            self.message = fill(t("{}: {}"), &[&name, &e]);
        }
    }

    // ------------------------------------------------------ caustics: bake --

    /// File of the render that P, the albedos and the camera come from (aovs input, otherwise the image).
    fn caus_render_file(&self, id: usize) -> Option<String> {
        let n = self.engine.graph.get(id)?;
        let src = n.inputs.get(2).copied().flatten().or(n.inputs.first().copied().flatten())?;
        self.engine.upstream_file(src)
    }

    /// Folders where bakes are searched / written: "caustics" next to the scene, then the local folder.
    fn caus_bake_dirs(&self) -> Vec<PathBuf> {
        let mut v = Vec::new();
        if let Some(d) = self.graph_path.as_ref().and_then(|p| p.parent()) {
            v.push(d.join("caustics"));
        }
        v.push(caustics_bake::local_root().join("bake"));
        v
    }

    fn caus_params(&mut self, id: usize) -> Option<&mut adam_engine::CausticsParams> {
        match self.engine.graph.get_mut(id).map(|n| &mut n.kind) {
            Some(NodeKind::Caustics(cp)) => Some(cp),
            _ => None,
        }
    }

    fn caus_act(&mut self, id: usize, a: CausAction) {
        match a {
            CausAction::FromRender => {
                let Some(file) = self.caus_render_file(id) else {
                    self.message = t("Caustics: connect the render (Read) to the main or aovs input first").into();
                    return;
                };
                let Some(usd) = caustics_bake::usd_from_render(Path::new(&file)) else {
                    self.message = t("Caustics: this render has no USD scene in its metadata (husk:usd_file; lost when tiles are stitched or the file is rewritten): choose the scene with “Open…”").into();
                    return;
                };
                if let Some(cp) = self.caus_params(id) {
                    cp.usd = usd.clone();
                }
                let bakes = caustics_bake::bakes_for_usd(&usd, &self.caus_bake_dirs());
                self.message = match bakes.first() {
                    Some(b) => {
                        self.caus_attach(id, b.clone());
                        fill(t("Caustics: scene {} — latest bake connected ({} found)"), &[&usd, &bakes.len()])
                    }
                    None => fill(t("Caustics: scene {} — not baked yet: Analyze, then Bake"), &[&usd]),
                };
            }
            CausAction::Scan => self.caus_scan(id),
            CausAction::Bake => self.caus_bake(id),
            CausAction::Cancel => {
                self.caus_runner.cancel();
                self.message = t("Caustics: cancelled").into();
            }
        }
    }

    fn caus_scan(&mut self, id: usize) {
        let usd = self.caus_params(id).map(|cp| cp.usd.clone()).unwrap_or_default();
        if usd.is_empty() {
            self.message = t("Caustics: no USD scene (“From render” or “Open…”)").into();
            return;
        }
        let job = serde_json::json!({"mode": "scan", "usd": self.engine.resolve_path(&usd), "rescan": false});
        if let Err(e) = self.caus_runner.start(id, caustics_bake::JobKind::Scan, job, None) {
            self.message = fill(t("Caustics: {}"), &[&e]);
        }
    }

    fn caus_bake(&mut self, id: usize) {
        let Some(cp) = self.caus_params(id).map(|c| c.clone()) else { return };
        if cp.usd.is_empty() {
            self.message = t("Caustics: no USD scene (“From render” or “Open…”)").into();
            return;
        }
        if cp.lights.is_empty() {
            // like GearCaustics: analysis first, then the bake
            self.caus_runner.bake_after_scan = Some(id);
            self.caus_scan(id);
            return;
        }
        let quality = if cp.quality == 1 { "final" } else { "draft" };
        let mut camera = serde_json::Value::Null;
        if cp.map_mode == 0 {
            let cam = self.caus_render_file(id).and_then(|f| caustics_bake::camera_from_render(Path::new(&f), cp.quality == 0, cp.map_res));
            match cam {
                Some(c) => camera = c,
                None => {
                    self.message = t("Caustics: no usable camera in the render metadata (worldToNDC missing, or broken when the tiles were stitched) — switch to “floor map”").into();
                    return;
                }
            }
        }
        let light_gain: serde_json::Map<String, serde_json::Value> =
            cp.lights.iter().map(|l| (l.name.clone(), serde_json::json!(if l.on { l.gain } else { 0.0 }))).collect();
        let virt: Vec<serde_json::Value> = cp
            .virtual_lights
            .iter()
            .enumerate()
            .filter(|(_, v)| v.on)
            .map(|(i, v)| {
                serde_json::json!({"name": format!("virtual{}", i + 1), "azimuth": v.azimuth, "elevation": v.elevation,
                    "distance": v.distance, "size": v.size, "intensity": v.intensity, "color": v.color})
            })
            .collect();
        let rough: serde_json::Map<String, serde_json::Value> =
            adam_engine::caustics::GROUPS.iter().zip(cp.rough).map(|(g, r)| (g.to_string(), serde_json::json!(r))).collect();
        let name = self.engine.graph.get(id).map(|n| n.name.clone()).unwrap_or_else(|| "Caustics".into());
        let out = self.caus_bake_dirs()[0].join(format!("{name}_{quality}_{:03}.exr", cp.bake_count + 1));
        let job = serde_json::json!({"mode": "bake", "usd": self.engine.resolve_path(&cp.usd), "out": out.to_string_lossy().replace('\\', "/"), "quality": quality,
            "light_gain": light_gain, "virtual": virt, "focus": cp.focus, "camera": camera, "rough_scale": rough});
        if let Err(e) = self.caus_runner.start(id, caustics_bake::JobKind::Bake, job, Some(out)) {
            self.message = fill(t("Caustics: {}"), &[&e]);
        }
    }

    /// Connects the baked texture `exr` to the node's texture input (the existing Read is reused).
    fn caus_attach(&mut self, id: usize, exr: PathBuf) {
        // the exact bake file (never a sequence: successive bakes are numbered)
        let keep = exr.to_string_lossy().replace('\\', "/");
        let (src, keep) = match self.engine.source_for_path(&exr).map(|s| (s, keep)) {
            Ok(v) => v,
            Err(e) => {
                self.message = fill(t("Caustics: {}: {}"), &[&exr.display(), &e]);
                return;
            }
        };
        let name = exr.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "bake".into());
        let cur = self.engine.graph.get(id).and_then(|n| n.inputs.get(1).copied().flatten());
        match cur.filter(|&r| matches!(self.engine.graph.get(r).map(|n| &n.kind), Some(NodeKind::Read { .. }))) {
            Some(r) => {
                if let Some(n) = self.engine.graph.get_mut(r) {
                    let space = n.kind.exr_space().to_string();
                    n.kind = NodeKind::read(src, keep);
                    n.kind.set_exr_space(space);
                    n.name = name;
                }
            }
            None => {
                let pos = self.engine.graph.get(id).map(|n| [n.pos[0] + 230.0, n.pos[1] - 130.0]).unwrap_or([0.0, 0.0]);
                let r = self.engine.graph.add(&name, NodeKind::read(src, keep), vec![], pos);
                self.engine.graph.connect(r, id, 1);
            }
        }
    }

    /// Tracking of the bake / analysis in progress (every frame).
    fn caus_poll(&mut self) {
        let Some(done) = self.caus_runner.poll() else { return };
        let id = done.node;
        match (done.kind, done.result) {
            (_, Err(e)) => {
                self.caus_runner.bake_after_scan = None;
                self.message = fill(t("Caustics: failed — {}"), &[&e]);
                trace(&self.message.clone());
            }
            (caustics_bake::JobKind::Scan, Ok(res)) => {
                let lights: Vec<adam_engine::caustics::CausticsLight> = res
                    .get("lights")
                    .and_then(|l| l.as_array())
                    .map(|a| {
                        a.iter()
                            .map(|l| adam_engine::caustics::CausticsLight {
                                name: l.get("name").and_then(|v| v.as_str()).unwrap_or("").into(),
                                on: l.get("default_on").and_then(|v| v.as_bool()).unwrap_or(false),
                                gain: 1.0,
                                usable: l.get("usable").and_then(|v| v.as_bool()).unwrap_or(true),
                                default_on: l.get("default_on").and_then(|v| v.as_bool()).unwrap_or(false),
                                angle: l.get("angle").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                                reason: l.get("reason").and_then(|v| v.as_str()).unwrap_or("").into(),
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let n_on = lights.iter().filter(|l| l.on).count();
                if let Some(cp) = self.caus_params(id) {
                    // settings already made on a light are kept
                    let old = std::mem::take(&mut cp.lights);
                    cp.lights = lights
                        .into_iter()
                        .map(|mut l| {
                            if let Some(o) = old.iter().find(|o| o.name == l.name) {
                                l.on = o.on;
                                l.gain = o.gain;
                            }
                            l
                        })
                        .collect();
                    self.message = fill(t("Caustics: {} light(s), {} small source(s) on by default"), &[&cp.lights.len(), &n_on]);
                }
                if self.caus_runner.bake_after_scan.take() == Some(id) {
                    self.caus_bake(id);
                }
            }
            (caustics_bake::JobKind::Bake, Ok(res)) => {
                if let Some(cp) = self.caus_params(id) {
                    cp.bake_count += 1;
                }
                let secs = res.get("seconds").and_then(|v| v.as_f64()).unwrap_or(0.0);
                if let Some(out) = done.out {
                    self.caus_attach(id, out.clone());
                    self.message = fill(t("Caustics: baked in {} s — {}"), &[&format!("{secs:.0}"), &out.display()]);
                    trace(&self.message.clone());
                }
            }
        }
    }
}

/// Caustics panel actions that launch a job (handled after the panel is drawn).
enum CausAction {
    FromRender,
    Scan,
    Bake,
    Cancel,
}

impl App {
    /// RAM almost full (another hungry program, big scene): Gear Comp frees its
    /// least recently used layers (re-read when needed, identical) instead of crashing
    /// when Windows refuses an allocation. Once per second, not while opening a scene.
    fn ram_guard(&mut self, now: f64) {
        if now - self.ram_check_t < 1.0 || self.opening.is_some() {
            return;
        }
        self.ram_check_t = now;
        let Some([avail, total, commit, _]) = oom::ram_mb() else { return };
        let margin = oom::margin_mb(total);
        let low = avail.min(commit);
        if low >= margin {
            return;
        }
        let need = (margin * 3 / 2 - low) << 20;
        let mut freed = adam_engine::seq::ram_trim(need);
        if freed < need {
            freed += self.engine.trim_ram(need - freed);
        }
        if freed > 0 {
            let go = format!("{:.1}", freed as f64 / (1u64 << 30) as f64);
            self.message = fill(t("Memory almost full: {} GB of layers released (re-read when needed)"), &[&go]);
            note!("RAM: {low} MB free, {go} GB of layers freed");
        }
    }
}

impl eframe::App for App {
    // GEAR_COMP_TEST_UNDO: real simulated keys, mouse over the graph: Delete on the selected
    // node, then Ctrl+Z; node count logged in the GEAR_COMP_DIAG log at each step.
    fn raw_input_hook(&mut self, _ctx: &egui::Context, raw: &mut egui::RawInput) {
        // whether a text field has the keyboard, before egui's own Esc handling lets go of it
        guide_ui::note_typing(_ctx);
        crate::shortcuts::note_capturing(_ctx);
        // Space held over a panel (its right-click menu), the pointer moved into the panel the
        // keyboard went to (scene_tabs.rs)
        self.scene_raw_input(_ctx, raw);
        // the assistant clicking in the interface
        guide_ui::drive(_ctx, raw);
        // an outside agent's drag in the viewer (viewer_drag)
        viewer_drag::drive(_ctx, raw);
        addon_panels::test_pointer(raw);
        // GEAR_COMP_TEST_DROP=<file>: that file dropped on the window once Gear Comp has started (loading
        // screen tests), as Explorer drops it
        if let Some(p) = std::env::var_os("GEAR_COMP_TEST_DROP").filter(|_| raw.time.is_some_and(|t| t > 8.0)) {
            static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !DONE.swap(true, std::sync::atomic::Ordering::SeqCst) {
                diag_line(&format!("drop: {}", PathBuf::from(&p).display()));
                #[derive(Debug)]
                struct TestDrop(PathBuf);
                impl egui::DroppedFile for TestDrop {
                    fn path(&self) -> &Path {
                        &self.0
                    }
                    fn bytes(&self) -> Result<Vec<u8>, String> {
                        std::fs::read(&self.0).map_err(|e| e.to_string())
                    }
                }
                raw.dropped_files.push(std::sync::Arc::new(TestDrop(PathBuf::from(p))));
            }
        }
        // a scene (.gcomp) dropped anywhere on the window (graph, viewer…): opened, after the
        // save question; the other dropped files go on to the graph (Reads)
        let is_scene = |p: &Path| adam_core::scene::is_scene(p) || sam::is_sam(p);
        if let Some(p) = raw.dropped_files.iter().map(|f| f.path().to_path_buf()).find(|p| is_scene(p)) {
            raw.dropped_files.retain(|f| !is_scene(f.path()));
            self.agent_open = Some(p);
        }
        // a scene of another software (.nk…) with a converter: converted, then opened
        if let Some(p) = raw.dropped_files.iter().map(|f| f.path().to_path_buf()).find(|p| import_scene::importer_for(p).is_some()) {
            raw.dropped_files.retain(|f| import_scene::importer_for(f.path()).is_none());
            self.import_req = Some(p);
        }
        // shortcuts from a detached window, replayed here
        if std::mem::take(&mut self.forward_mods) {
            raw.events.push(egui::Event::ModifiersChanged(egui::Modifiers::NONE));
        }
        for (key, m) in std::mem::take(&mut self.forward_keys) {
            raw.events.push(egui::Event::ModifiersChanged(m));
            raw.events.push(egui::Event::Key { key, physical_key: Some(key), pressed: true, repeat: false, modifiers: m });
            raw.events.push(egui::Event::Key { key, physical_key: Some(key), pressed: false, repeat: false, modifiers: m });
            self.forward_mods = true;
        }
        // GEAR_COMP_TEST_ZOOM=<notches>: once the scene is open and cached, wheel notches over the
        // viewer centre (one per frame), then each frame's duration in the GEAR_COMP_DIAG log for
        // 60 s, and Gear Comp quits
        if let Some(notches) = std::env::var("GEAR_COMP_TEST_ZOOM").ok().and_then(|v| v.parse::<u32>().ok()) {
            thread_local! { static Z: std::cell::Cell<(u32, Option<Instant>, Option<Instant>)> = const { std::cell::Cell::new((0, None, None)) }; }
            let (mut k, mut t0, last) = Z.with(|c| c.get());
            let now = Instant::now();
            let ready = self.boot.is_none() && self.opening.is_none() && self.caching_wait.is_none();
            if ready || t0.is_some() {
                let t = *t0.get_or_insert(now);
                k += 1;
                let dt = last.map(|l| now.duration_since(l).as_secs_f64() * 1e3).unwrap_or(0.0);
                diag_line(&format!("zoom test: frame {k} at {:.2} s, {dt:.0} ms since the previous one, zoom {:.3}, caching {}", now.duration_since(t).as_secs_f64(), self.scale, self.opening.is_some()));
                if let Some(r) = self.viewer_rect.filter(|_| k > 30 && k <= 30 + notches) {
                    raw.events.push(egui::Event::PointerMoved(r.center()));
                    raw.events.push(egui::Event::MouseWheel { unit: egui::MouseWheelUnit::Line, delta: egui::vec2(0.0, 1.0), phase: egui::TouchPhase::Move, modifiers: egui::Modifiers::NONE });
                }
                if now.duration_since(t).as_secs_f64() > 60.0 {
                    std::process::exit(0);
                }
            }
            Z.with(|c| c.set((k, t0, Some(now))));
            _ctx.request_repaint();
        }
        // GEAR_COMP_TEST_ZOOMLOOP=<seconds>: once open, the wheel in and out (100 % and 10 % in turn) around
        // a point moving over the viewer, across full resolution, one notch every 80 ms (about 2 s each way); each
        // frame computed in bands counted on stderr (not GEAR_COMP_DIAG, whose readback waits
        // for the card); Gear Comp quits at the end (a lost card shows as the usual loss)
        if let Some(secs) = std::env::var("GEAR_COMP_TEST_ZOOMLOOP").ok().and_then(|v| v.parse::<f64>().ok()) {
            thread_local! { static L: std::cell::Cell<(u64, u64, Option<Instant>, bool, u64)> = const { std::cell::Cell::new((0, 0, None, true, 0)) }; }
            let (mut k, mut bands, t0, mut zoom_in, mut notches) = L.with(|c| c.get());
            if self.boot.is_none() && self.opening.is_none() && self.caching_wait.is_none() {
                let t = t0.unwrap_or_else(Instant::now);
                k += 1;
                if self.engine.last_fit.is_some() {
                    bands += 1;
                }
                // the whole image fitted first (F over the viewer), then in, notch by notch, to 100 %
                // (one image pixel per screen pixel), out to about 10 %, and so on
                if let Some(r) = self.viewer_rect.filter(|_| k == 25) {
                    raw.events.push(egui::Event::PointerMoved(r.center()));
                    raw.events.push(egui::Event::Key { key: egui::Key::F, physical_key: Some(egui::Key::F), pressed: true, repeat: false, modifiers: egui::Modifiers::NONE });
                    raw.events.push(egui::Event::Key { key: egui::Key::F, physical_key: Some(egui::Key::F), pressed: false, repeat: false, modifiers: egui::Modifiers::NONE });
                }
                if let Some(r) = self.viewer_rect.filter(|_| k > 30 && t.elapsed().as_millis() as u64 / 80 > notches) {
                    if (zoom_in && self.scale <= 1.0) || (!zoom_in && self.scale >= 10.0) {
                        zoom_in = !zoom_in;
                        note!("zoom loop: turn at {:.0} % ({:.1} s), {bands} frames in bands", 100.0 / self.scale, t.elapsed().as_secs_f64());
                    }
                    notches += 1;
                    let a = notches as f32 * 0.05;
                    let at = r.center() + egui::vec2(a.cos() * r.width() * 0.3, a.sin() * r.height() * 0.3);
                    raw.events.push(egui::Event::PointerMoved(at));
                    raw.events.push(egui::Event::MouseWheel { unit: egui::MouseWheelUnit::Line, delta: egui::vec2(0.0, if zoom_in { 1.0 } else { -1.0 }), phase: egui::TouchPhase::Move, modifiers: egui::Modifiers::NONE });
                }
                if k % 300 == 0 {
                    note!("zoom loop: frame {k} at {:.1} s, zoom {:.3}, {bands} frames in bands", t.elapsed().as_secs_f64(), self.scale);
                }
                if t.elapsed().as_secs_f64() > secs {
                    note!("zoom loop: done, {k} frames, {bands} in bands, card lost: {}", self.engine.gpu_lost());
                    std::process::exit(0);
                }
                L.with(|c| c.set((k, bands, Some(t), zoom_in, notches)));
                _ctx.request_repaint();
            }
        }
        // GEAR_COMP_TEST_TWEAK=<Digital Film node>: once open, its film push and intensity changed at
        // each frame for 90 frames (like a slider dragged), then Gear Comp quits (GEAR_COMP_DIAG: each frame)
        if let Some(name) = std::env::var_os("GEAR_COMP_TEST_TWEAK") {
            thread_local! { static W: std::cell::Cell<u32> = const { std::cell::Cell::new(0) }; }
            if self.boot.is_none() && self.opening.is_none() && self.caching_wait.is_none() {
                let k = W.with(|c| { c.set(c.get() + 1); c.get() });
                let id = self.engine.graph.ids().find(|&i| self.engine.graph.get(i).is_some_and(|n| n.name.as_str() == name.to_string_lossy()));
                if let (true, Some(NodeKind::DigitalFilm(dp))) = (k > 30 && k <= 120, id.and_then(|i| self.engine.graph.get_mut(i)).map(|n| &mut n.kind)) {
                    dp.film.push = -0.68 + 0.04 * ((k % 9) as f32 - 4.0);
                    dp.film.intensity = 100.0 - 6.0 * (k % 5) as f32;
                    diag_line(&format!("tweak: frame {k}, push {:.2}, intensity {:.0}", dp.film.push, dp.film.intensity));
                }
                if k > 150 {
                    std::process::exit(0);
                }
                _ctx.request_repaint();
            }
        }
        if std::env::var_os("GEAR_COMP_TEST_UNDO").is_none() || self.boot.is_some() {
            return;
        }
        thread_local! { static K: std::cell::Cell<u32> = const { std::cell::Cell::new(0) }; }
        let k = K.with(|c| { c.set(c.get() + 1); c.get() });
        let r = self.graph_ui.last_rect;
        let n = self.engine.graph.ids().count();
        let key = |key: egui::Key, m: egui::Modifiers| {
            [egui::Event::Key { key, physical_key: Some(key), pressed: true, repeat: false, modifiers: m },
             egui::Event::Key { key, physical_key: Some(key), pressed: false, repeat: false, modifiers: m }]
        };
        if r.is_positive() && std::env::var("GEAR_COMP_TEST_UNDO").as_deref() != Ok("backdrop") {
            raw.events.push(egui::Event::PointerMoved(r.center()));
        }
        // GEAR_COMP_TEST_UNDO=backdrop: Shift+B around two nodes, then the backdrop dragged 100 px
        // by its title (do the nodes follow?), then Ctrl+drag (it alone?)
        if std::env::var("GEAR_COMP_TEST_UNDO").as_deref() == Ok("backdrop") {
            let (gpan, gzoom) = (self.graph_ui.pan, self.graph_ui.zoom);
            let to_scr = |q: [f32; 2]| r.min + gpan + egui::vec2(q[0], q[1]) * gzoom;
            let names = ["Ramp73", "Write70"];
            let pos_of = |e: &adam_engine::Engine| names.map(|nm| e.graph.ids().find(|&i| e.graph.get(i).is_some_and(|x| x.name == nm)).and_then(|i| e.graph.get(i)).map(|x| x.pos));
            let bd = self.engine.graph.notes.iter().rposition(|x| x.backdrop);
            let title = bd.map(|b| {
                let nt = &self.engine.graph.notes[b];
                to_scr([nt.pos[0] + 8.0, nt.pos[1] + 12.0])
            });
            let press = |raw: &mut egui::RawInput, at: egui::Pos2, down: bool, m: egui::Modifiers| {
                raw.events.push(egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: down, modifiers: m });
            };
            match k {
                100 => {
                    let ids: Vec<usize> = self.engine.graph.ids().filter(|&i| self.engine.graph.get(i).is_some_and(|x| names.contains(&x.name.as_str()))).collect();
                    self.graph_ui.selection = ids.iter().copied().collect();
                    // the two nodes moved close together at the view center, so the backdrop is visible
                    // graph at 100 %, the two nodes at the view center
                    let c = egui::vec2(5000.0, 4000.0);
                    self.graph_ui.zoom = 1.0;
                    self.graph_ui.pan = r.center() - r.min - c;
                    for (j, &i) in ids.iter().enumerate() {
                        if let Some(nd) = self.engine.graph.get_mut(i) {
                            nd.pos = [c.x - 60.0, c.y - 60.0 + 60.0 * j as f32];
                        }
                    }
                }
                101 => raw.events.push(egui::Event::PointerMoved(r.center())),
                102 => {
                    raw.events.push(egui::Event::PointerMoved(r.center()));
                    raw.events.push(egui::Event::ModifiersChanged(egui::Modifiers::SHIFT));
                    raw.events.extend(key(egui::Key::B, egui::Modifiers::SHIFT));
                }
                103 => raw.events.push(egui::Event::ModifiersChanged(egui::Modifiers::NONE)),
                110 => {
                    self.graph_ui.selection.clear();
                    diag_line(&format!("backdrop: {} backdrop(s), nodes {:?}", self.engine.graph.notes.iter().filter(|x| x.backdrop).count(), pos_of(&self.engine)));
                    if let Some(t) = title {
                        raw.events.push(egui::Event::PointerMoved(t));
                    }
                }
                112 => {
                    if let Some(t) = title {
                        press(raw, t, true, egui::Modifiers::NONE);
                    }
                }
                113..=122 => {
                    if k == 118 {
                        diag_line(&format!("backdrop: during, selected note {:?}, title on screen {:?}, graph {:?}, dragged {:?}, mouse {:?} down {}", self.graph_ui.notes.sel, title, r, _ctx.dragged_id(), _ctx.input(|i| i.pointer.latest_pos()), _ctx.input(|i| i.pointer.primary_down())));
                    }
                    if let Some(t) = title {
                        raw.events.push(egui::Event::PointerMoved(t + egui::vec2(10.0 * (k - 112) as f32, 0.0)));
                    }
                }
                123 => {
                    if let Some(t) = title {
                        press(raw, t, false, egui::Modifiers::NONE);
                    }
                }
                126 => diag_line(&format!("backdrop: after the drag {:?}", pos_of(&self.engine))),
                130 => {
                    raw.events.push(egui::Event::ModifiersChanged(egui::Modifiers::COMMAND));
                    if let Some(t) = title {
                        raw.events.push(egui::Event::PointerMoved(t));
                        press(raw, t, true, egui::Modifiers::COMMAND);
                    }
                }
                131..=140 => {
                    if let Some(t) = title {
                        raw.events.push(egui::Event::PointerMoved(t + egui::vec2(10.0 * (k - 130) as f32, 0.0)));
                    }
                }
                141 => {
                    if let Some(t) = title {
                        press(raw, t, false, egui::Modifiers::COMMAND);
                    }
                    raw.events.push(egui::Event::ModifiersChanged(egui::Modifiers::NONE));
                }
                145 => {
                    diag_line(&format!("backdrop: after Ctrl+drag {:?}, backdrop {:?}", pos_of(&self.engine), bd.map(|b| self.engine.graph.notes[b].pos)));
                    std::process::exit(0);
                }
                _ => {}
            }
            return;
        }
        // GEAR_COMP_TEST_UNDO=m: M key, mouse over the graph (Merge created?)
        if std::env::var("GEAR_COMP_TEST_UNDO").as_deref() == Ok("m") {
            match k {
                100 => {
                    diag_line(&format!("m: {n} nodes, selection {:?}", self.graph_ui.selected));
                    raw.events.extend(key(egui::Key::M, egui::Modifiers::NONE));
                }
                120 => {
                    let merges = self.engine.graph.ids().filter(|&i| matches!(self.engine.graph.get(i).map(|x| &x.kind), Some(NodeKind::Merge))).count();
                    diag_line(&format!("m: after M {n} nodes, {merges} Merge"));
                    std::process::exit(0);
                }
                _ => {}
            }
            return;
        }
        // GEAR_COMP_TEST_UNDO=unrecorded: a node moved (a step of the history), then moved again with
        // no action ending (as the wheel on a knob or the assistant change a setting), then
        // Ctrl+Z and Ctrl+Y: the undo takes back the second move alone, the redo brings it back
        if std::env::var("GEAR_COMP_TEST_UNDO").as_deref() == Ok("unrecorded") {
            let pos = |e: &Engine| e.graph.ids().next().and_then(|i| e.graph.get(i)).map(|x| x.pos);
            match k {
                100 => {
                    diag_line(&format!("unrecorded: start {:?}, history {}", pos(&self.engine), self.undo.len()));
                    if let Some(x) = self.engine.graph.nodes.iter_mut().flatten().next() {
                        x.pos[0] += 10.0;
                    }
                    self.graph_ui.acted = true;
                }
                110 => {
                    if let Some(x) = self.engine.graph.nodes.iter_mut().flatten().next() {
                        x.pos[1] += 10.0;
                    }
                    diag_line(&format!("unrecorded: two moves {:?}, history {}", pos(&self.engine), self.undo.len()));
                }
                120 => {
                    raw.events.push(egui::Event::ModifiersChanged(egui::Modifiers::COMMAND));
                    raw.events.extend(key(egui::Key::Z, egui::Modifiers::COMMAND));
                }
                121 => raw.events.push(egui::Event::ModifiersChanged(egui::Modifiers::NONE)),
                130 => {
                    diag_line(&format!("unrecorded: after Ctrl+Z {:?}, history {}", pos(&self.engine), self.undo.len()));
                    raw.events.push(egui::Event::ModifiersChanged(egui::Modifiers::COMMAND));
                    raw.events.extend(key(egui::Key::Y, egui::Modifiers::COMMAND));
                }
                131 => raw.events.push(egui::Event::ModifiersChanged(egui::Modifiers::NONE)),
                140 => {
                    diag_line(&format!("unrecorded: after Ctrl+Y {:?}, history {}", pos(&self.engine), self.undo.len()));
                    std::process::exit(0);
                }
                _ => {}
            }
            return;
        }
        // GEAR_COMP_TEST_UNDO=save: Ctrl+S as if coming from a detached window (replay)
        if std::env::var("GEAR_COMP_TEST_UNDO").as_deref() == Ok("save") {
            match k {
                100 => {
                    if let Some(n) = self.engine.graph.get_mut(0) {
                        n.pos[0] += 10.0;
                    }
                    self.graph_ui.acted = true;
                }
                110 => {
                    diag_line(&format!("save: modified before Ctrl+S {}", self.modified()));
                    self.forward_keys.push((egui::Key::S, egui::Modifiers::COMMAND));
                }
                130 => {
                    diag_line(&format!("save: modified after Ctrl+S {}", self.modified()));
                    std::process::exit(0);
                }
                _ => {}
            }
            return;
        }
        match k {
            100 => {
                let target = self.engine.graph.ids().find(|&i| self.engine.graph.get(i).is_some_and(|x| x.name == std::env::var("GEAR_COMP_TEST_UNDO").unwrap_or_default()));
                self.graph_ui.selected = target;
                self.graph_ui.selection.clear();
                diag_line(&format!("undo: {n} nodes, selection {target:?}, graph {r:?}"));
            }
            110 => {
                raw.events.extend(key(egui::Key::Delete, egui::Modifiers::NONE));
            }
            130 => {
                diag_line(&format!("undo: after Del {n} nodes, history {}", self.undo.len()));
                raw.events.push(egui::Event::ModifiersChanged(egui::Modifiers::COMMAND));
                raw.events.extend(key(egui::Key::Z, egui::Modifiers::COMMAND));
            }
            131 => raw.events.push(egui::Event::ModifiersChanged(egui::Modifiers::NONE)),
            150 => {
                diag_line(&format!("undo: after Ctrl+Z {n} nodes, history {}, message {}", self.undo.len(), self.message));
                std::process::exit(0);
            }
            _ => {}
        }
    }

    /// A proper end (the scene saved, or its changes given up at the save question): its backup
    /// goes, so that one found at the next start means Gear Comp did not close properly; the
    /// scene copies of the background renders that will not start go too.
    fn on_exit(&mut self) {
        self.backup_leave();
        self.close_flipbooks();
        // the scenes of the other tabs were saved or given up at the quit question too
        self.backup_leave_stored();
        self.render_queue.leave();
        // the OpenFX plug-ins' host processes, and their frame files
        adam_ofx::client::shutdown();
        // the add-ons' programs, and theirs
        self.addon_panels = Default::default();
        adam_engine::addon_programs::let_go();
        // a window capture cut short: said stopped, and with --exit the code says so (1)
        if self.capture_interrupted() {
            std::process::exit(1);
        }
    }

    /// Runs before each pass, and alone while the window is minimised or covered (nothing drawn):
    /// a window capture's clocks and limits (capture.rs).
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.capture_watch(ctx);
    }

    fn ui(&mut self, root: &mut egui::Ui, _frame: &mut eframe::Frame) {
        trace("start of the frame");
        if self.main_hwnd == 0 {
            self.main_hwnd = main_window_handle(_frame);
        }
        // Smaller, the top bar's workspace tabs run over its menus and the panels squeeze their text a letter a
        // line: the window stops at 1100 x 700 points once the splash (smaller) has handed over. On a screen not
        // much bigger (a laptop at 150 %: 1280 x 720 points) the limit is cut to fit it, or the window ran past
        // the screen's edge, maximised too. egui turns the limit into pixels at the window's scale of the moment,
        // so it is given again whenever the scale or the screen changes.
        if self.boot.is_none() {
            static MIN_SIZE_PX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let ctx = root.ctx();
            let mut min = egui::vec2(1100.0, 700.0);
            if let Some(mon) = ctx.input(|i| i.viewport().monitor_size).filter(|m| m.x > 0.0 && m.y > 0.0) {
                min = min.min(mon * 0.85);
            }
            let px = (min * ctx.pixels_per_point()).round();
            let key = ((px.x as u64) << 32) | px.y as u64;
            if MIN_SIZE_PX.swap(key, std::sync::atomic::Ordering::Relaxed) != key {
                ctx.send_viewport_cmd(egui::ViewportCommand::MinInnerSize(min));
            }
        }
        corner_icon::set(_frame, root.ctx().system_theme() == Some(egui::Theme::Light));
        background::frame(root.ctx());
        screenshot_hook(root.ctx());
        self.capture_shots(root.ctx());
        // a numeric field validated with Enter keeps the keyboard (numfield)
        numfield::frame_start(root.ctx());
        // a lost graphics device: emergency copy, nothing evaluated, the message only
        if self.gpu_frame(root) {
            return;
        }
        // a Read of a RAW whose settings changed (Deep Denoise, the demosaicing, an undo): its file
        // demosaiced again as they ask, on a thread of its own (the Read shows what it showed
        // meanwhile); a finished one put in place
        if let Some(e) = self.engine.settle_raw_reads().into_iter().next() {
            self.message = crate::i18n::t_dyn(&e);
        }
        self.raw_jobs_card(root.ctx());
        // GEAR_COMP_TEST_VIEWER=<json>: viewer_settings applied 5 s after start, plus "workspace"
        // (a preset's name), "b_view" (viewer input given to B's node id) and "scope" (0 waveform,
        // 1 parade, 2 vectorscope, 3 RGB overlay) (tests)
        if let Ok(js) = std::env::var("GEAR_COMP_TEST_VIEWER") {
            static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if root.ctx().input(|i| i.time) > 5.0 && !DONE.swap(true, std::sync::atomic::Ordering::SeqCst) {
                let a: serde_json::Value = serde_json::from_str(&js).unwrap_or_default();
                if let Some(w) = a.get("workspace").and_then(serde_json::Value::as_str) {
                    self.apply_workspace(w);
                }
                if let Some(b) = a.get("b_view").and_then(serde_json::Value::as_u64) {
                    let k = a.get("b_input").and_then(serde_json::Value::as_u64).unwrap_or(2).clamp(1, 4) as usize - 1;
                    self.engine.graph.set_viewer(k, Some(b as usize));
                }
                if let Some(m) = a.get("scope").and_then(serde_json::Value::as_u64) {
                    self.scopes.mode = (m as usize).min(scopes::MODES.len() - 1);
                }
                let sel = self.graph_ui.selected;
                let r = viewer_settings(&a, &mut self.review, &mut self.compare, &mut self.exposure, &mut self.prefs, &mut self.engine, sel, (&mut self.view3d, &mut self.view3d_keep), &mut self.v2d);
                trace(&format!("GEAR_COMP_TEST_VIEWER: {r:?}"));
            }
        }
        // Digital Film grain computed separately: redraw until it is ready
        if self.engine.dfilm_poll() || self.engine.texture_busy() {
            root.ctx().request_repaint_after(std::time::Duration::from_millis(100));
        }
        if self.boot.is_some() {
            // the opening window cut to the image's rounded rectangle (its corners are really
            // empty, and Windows draws no frame around it); back to a plain window at the end
            #[cfg(windows)]
            {
                let b = self.boot.as_mut().expect("boot");
                b.frames += 1;
                // shown only when the start takes a while (a scene's files to open): a quick start
                // goes straight to the window, without the opening screen
                let shown = b.frames > splash::HIDDEN_FRAMES && b.t0.elapsed().as_secs_f32() >= splash::show_after();
                b.seen |= shown;
                splash::cloak(_frame, !shown);
                splash::round_window(_frame, root.ctx(), true, shown);
            }
            self.boot_frame(root);
            // the opening is over: hidden while the window loses its shape and takes its size
            #[cfg(windows)]
            if self.boot.is_none() {
                splash::cloak(_frame, true);
                splash::round_window(_frame, root.ctx(), false, false);
                self.reveal_in = splash::HIDDEN_FRAMES;
            }
            return;
        }
        #[cfg(windows)]
        if self.reveal_in > 0 {
            self.reveal_in -= 1;
            if self.reveal_in == 0 {
                splash::cloak(_frame, false);
            }
            root.ctx().request_repaint();
        }
        // the window's caption is the top band's (Windows' title bar taken off), once the opening
        // screen has handed over (titlebar.rs)
        titlebar::install(_frame, root.ctx());
        self.ram_guard(root.ctx().input(|i| i.time));
        self.caching_poll(&root.ctx().clone());
        display_check(&mut self.engine, root.ctx());
        self.refresh_write_issues();
        {
            // the window resized for a capture: the image fitted again while it settles (15 s)
            if std::env::var_os("GEAR_COMP_TEST_WINDOW").is_some() && root.ctx().input(|i| i.time) < 15.0 {
                self.fit_pending = true;
                // (a first layout: its columns fitted again at the new size, as at a real first start)
                static FIRST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *FIRST.get_or_init(|| layout_path().is_none_or(|p| !p.exists())) {
                    self.column_fit = true;
                }
            }
            // GEAR_COMP_TEST_CHAT: an exchange in the assistant's panel (captures of its bubbles)
            if std::env::var_os("GEAR_COMP_TEST_CHAT").is_some() && self.assistant.lines.is_empty() {
                self.assistant.lines.push(crate::assistant::Line::User("Why does the seat look warmer than on the plate?".into()));
                self.assistant.lines.push(crate::assistant::Line::Model("Grade1 applies a gain of 1.18 / 1.16 / 1.12 on the seat, through the Cryptomatte mask “Seat”. Red is pushed about 5 % more than blue.".into()));
                if std::env::var("GEAR_COMP_TEST_CHAT").is_ok_and(|v| v == "done") {
                    self.assistant.lines.push(crate::assistant::Line::Done("Gain balanced".into()));
                } else {
                    let s = |l: &str, d: &str| crate::assistant::Suggestion { label: l.into(), done: d.into(), request: l.into() };
                    self.assistant.suggestions = vec![s("Balance the gain", "Gain balanced"), s("Wipe before / after", "Wipe shown"), s("Select Grade1", "Grade1 selected")];
                    self.assistant.suggest_line = 1;
                }
            }
            // F11: full screen (no title bar nor border; the layout stays the same), wherever the
            // focus is, a text field included
            if root.ctx().input(|i| keys::pressed(i, Act::FullScreen)) {
                self.toggle_fullscreen(root.ctx());
            }
            // Alt+T: node thumbnails shown or not (View menu, the graph's right-click)
            if !root.ctx().egui_wants_keyboard_input() && root.ctx().input(|i| keys::pressed(i, Act::Thumbnails)) {
                self.thumbs.enabled = !self.thumbs.enabled;
            }
            if std::mem::take(&mut self.graph_ui.toggle_thumbs) {
                self.thumbs.enabled = !self.thumbs.enabled;
            }
            // GEAR_COMP_TEST_ASSISTANT: the assistant panel open (every frame: its preferences load late; not saved)
            if std::env::var_os("GEAR_COMP_TEST_ASSISTANT").is_some() {
                self.assistant.prefs.panel_open = true;
            }
        }
        // tests (screenshots): GEAR_COMP_TEST_SELECT=<node> selects that node once the scene is up;
        // GEAR_COMP_TEST_PREFS: Settings open at the same time
        {
            static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if root.ctx().input(|i| i.time) > 3.0 && !DONE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                if let Some(name) = std::env::var_os("GEAR_COMP_TEST_SELECT") {
                    let name = name.to_string_lossy().to_string();
                    if let Some(id) = self.engine.graph.ids().find(|&i| self.engine.graph.get(i).is_some_and(|n| n.name == name)) {
                        self.graph_ui.selected = Some(id);
                        self.graph_ui.selection = [id].into_iter().collect();
                    }
                }
                // GEAR_COMP_TEST_PANEL=<add-on>/<panel>: that panel open
                if let Some(i) = std::env::var("GEAR_COMP_TEST_PANEL").ok().and_then(|k| addon_panels::by_key(&k)) {
                    self.show_tab(i);
                }
                if std::env::var_os("GEAR_COMP_TEST_PREFS").is_some() {
                    self.open_prefs();
                }
                // GEAR_COMP_TEST_CUSTOMIZE: the Customise window open at startup (captures)
                if std::env::var_os("GEAR_COMP_TEST_CUSTOMIZE").is_some() {
                    self.dialogs.customize = true;
                }
                // GEAR_COMP_TEST_BAR_FOLDED: the viewer bar folded to its summary line
                if std::env::var_os("GEAR_COMP_TEST_BAR_FOLDED").is_some() {
                    root.ctx().data_mut(|d| d.insert_persisted(egui::Id::new("vb_all_folded"), true));
                }
                // GEAR_COMP_TEST_WORKSPACE=<name>: that layout; GEAR_COMP_TEST_SCOPE=k: that scope (0 waveform,
                // 1 parade, 2 vectorscope, 3 RGB overlay); GEAR_COMP_TEST_PLAY: playback started (scopes during playback)
                if let Some(w) = std::env::var_os("GEAR_COMP_TEST_WORKSPACE") {
                    self.apply_workspace(&w.to_string_lossy());
                }
                if let Some(k) = std::env::var("GEAR_COMP_TEST_SCOPE").ok().and_then(|k| k.parse::<usize>().ok()) {
                    self.scopes.mode = k.min(scopes::MODES.len() - 1);
                }
                if std::env::var_os("GEAR_COMP_TEST_PLAY").is_some() {
                    self.timeline.play(1);
                }
                // GEAR_COMP_TEST_PANIC: a worker thread panics (the process must end once reported);
                // =recoverable: inside adam_core::panics::recoverable (it must keep running)
                if let Ok(k) = std::env::var("GEAR_COMP_TEST_PANIC") {
                    std::thread::spawn(move || {
                        if k == "recoverable" {
                            let _ = adam_core::panics::recoverable(|| panic!("test panic, recoverable"));
                        } else {
                            panic!("test panic in a worker thread");
                        }
                    });
                }
            }
        }
        // tests: GEAR_COMP_TEST_VIEWS=name,name…: displays these nodes one after the other, every 40 s
        if let Some(v) = std::env::var_os("GEAR_COMP_TEST_VIEWS") {
            let now = root.ctx().input(|i| i.time);
            let names: Vec<String> = v.to_string_lossy().split(',').map(|s| s.trim().to_string()).collect();
            let k = (now / 40.0) as usize;
            if k >= 1 && k <= names.len() {
                let id = self.engine.graph.ids().find(|&i| self.engine.graph.get(i).is_some_and(|n| n.name == names[k - 1]));
                if id.is_some() && self.graph_ui.viewed != id {
                    note!("TESTVIEW {:.1} s: {}", now, names[k - 1]);
                    self.engine.graph.set_viewed(id);
                    self.graph_ui.viewed = id;
                }
            }
        }
        // tests: GEAR_COMP_TEST_READ=<file> loads a Read at 6 s; GEAR_COMP_TEST_RECOMPOSE: Alt+A at 14 s
        {
            let now = root.ctx().input(|i| i.time);
            static STEP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
            use std::sync::atomic::Ordering::SeqCst;
            if let (Some(p), true) = (std::env::var_os("GEAR_COMP_TEST_READ"), now > 6.0 && STEP.load(SeqCst) == 0) {
                STEP.store(1, SeqCst);
                if let Ok((src, keep)) = self.engine.read_file(Path::new(&p)) {
                    let r = self.engine.graph.add("ReadTest", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
                    self.engine.settle_raw_read(r, false);
                    self.engine.graph.set_viewed(Some(r));
                    self.graph_ui.viewed = Some(r);
                    self.graph_ui.selected = Some(r);
                    // GEAR_COMP_TEST_CRYPTO: a Grade under this Read, then a Cryptomatte created with the Grade selected
                    if std::env::var_os("GEAR_COMP_TEST_CRYPTO").is_some() {
                        self.graph_ui.selection = [r].into_iter().collect();
                        self.graph_ui.create_node(&mut self.engine, egui::Pos2::ZERO, NodeKind::ColorGrade(Box::default()), egui::pos2(0.0, 150.0), true);
                        let crypto = NodeKind::Cryptomatte { layer: String::new(), selection: vec![], matte_only: false, preview: true, strokes: vec![], edge_colours: true };
                        self.graph_ui.create_node(&mut self.engine, egui::Pos2::ZERO, crypto, egui::pos2(300.0, 150.0), false);
                        self.graph_ui.frame_all();
                    }
                    // GEAR_COMP_TEST_ANIM: a Chromatic under this Read, amount animated (keys 1 and 50), frame 25
                    if std::env::var_os("GEAR_COMP_TEST_ANIM").is_some() {
                        let c = self.engine.graph.add("Chromatic1", NodeKind::Chromatic(Box::default()), vec![Some(r), None], [0.0, 120.0]);
                        let mut cv = adam_engine::Curve::default();
                        cv.set_key(1.0, 0.0);
                        cv.set_key(50.0, 1.0);
                        if let Some(n) = self.engine.graph.get_mut(c) {
                            n.anim.insert("/kind/Chromatic/amount".into(), cv);
                        }
                        self.engine.graph.set_viewed(Some(c));
                        self.graph_ui.viewed = Some(c);
                        self.graph_ui.selected = Some(c);
                        self.engine.set_frame(25);
                    }
                    // GEAR_COMP_TEST_HSHUFFLE: a HardShuffle under this Read, selected (B = A = the Read)
                    if std::env::var_os("GEAR_COMP_TEST_HSHUFFLE").is_some() {
                        let hp = adam_engine::HardShuffleParams { in2: "N".into(), out2: "mine".into(), map1: [2, 1, 0, -2], ..Default::default() };
                        let h = self.engine.graph.add("HardShuffle1", NodeKind::HardShuffle(Box::new(hp)), vec![Some(r), Some(r)], [0.0, 120.0]);
                        self.engine.graph.set_viewed(Some(h));
                        self.graph_ui.viewed = Some(h);
                        self.graph_ui.selected = Some(h);
                    }
                }
            }
            if std::env::var_os("GEAR_COMP_TEST_RECOMPOSE").is_some() && now > 14.0 && STEP.load(SeqCst) == 1 {
                STEP.store(2, SeqCst);
                self.recompose_request = self.graph_ui.selected;
            }
        }
        // cache measurement: GEAR_COMP_TEST_CACHE=<node to paint>: cold 1:1 zoom, back, 1:1 zoom
        // (warm), 10 s of painting, 1:1 zoom; for each step, time until calm and tiles
        // computed / uploaded / discarded
        if let Ok(target) = std::env::var("GEAR_COMP_TEST_CACHE") {
            use std::sync::Mutex;
            struct St {
                phase: usize,
                t0: Instant,
                last_change: Instant,
                quiet: u32,
                base: adam_engine::Stats,
                prev: (u32, u32),
            }
            static S: Mutex<Option<St>> = Mutex::new(None);
            let ctx = root.ctx().clone();
            ctx.request_repaint();
            let life = self.engine.lifetime;
            let mut g = S.lock().unwrap();
            let st = g.get_or_insert_with(|| St { phase: 0, t0: Instant::now(), last_change: Instant::now(), quiet: 0, base: life, prev: (0, 0) });
            let names = ["full frame (start)", "zoom 1:1 cold", "back to full frame", "zoom 1:1 warm", "back to full frame", "painting 10 s", "zoom 1:1 after painting"];
            let cur = (life.jobs, life.uploads);
            if cur != st.prev {
                st.last_change = Instant::now();
                st.quiet = 0;
                st.prev = cur;
            } else {
                st.quiet += 1;
            }
            let painting = st.phase == 5;
            let id = self.engine.graph.ids().find(|&i| self.engine.graph.get(i).is_some_and(|n| n.name == target));
            if painting {
                let a = st.t0.elapsed().as_secs_f32() * 1.5;
                let (w, h) = self.graph_ui.viewed.map(|v| self.engine.graph.size(v, &self.engine.sources)).unwrap_or((1000, 1000));
                let pt = [w as f32 * (0.5 + 0.25 * a.cos()), h as f32 * (0.5 + 0.25 * a.sin())];
                if let Some(NodeKind::RotoPaint { strokes }) = id.and_then(|i| self.engine.graph.get_mut(i)).map(|n| &mut n.kind) {
                    if st.t0.elapsed().as_secs_f32() < 0.05 || strokes.is_empty() {
                        strokes.push(adam_engine::PaintStroke { tool: adam_engine::PaintTool::Paint, stroke: adam_engine::Stroke { add: true, radius: 150.0, hardness: 0.6, opacity: 1.0, flow: 1.0, spacing: 0.25, points: vec![pt] }, color: [1.0, 0.2, 0.1, 1.0], offset: [0.0, 0.0], lifetime: Lifetime::All, effect: 0.0 });
                    } else if let Some(s) = strokes.last_mut() {
                        s.stroke.points.push(pt);
                    }
                }
            }
            let done = if painting { st.t0.elapsed().as_secs_f32() > 10.0 } else { st.quiet > 30 || st.t0.elapsed().as_secs_f32() > 30.0 };
            if done {
                let d = life;
                let b = st.base;
                let settle = if painting { st.t0.elapsed() } else { st.last_change.saturating_duration_since(st.t0) };
                note!(
                    "CACHE {:<26} {:>7.0} ms  computed {:>6}  sent {:>5}  dropped {:>6}  found {:>7}",
                    names[st.phase],
                    settle.as_secs_f64() * 1e3,
                    d.jobs - b.jobs,
                    d.uploads - b.uploads,
                    d.evictions - b.evictions,
                    d.cache_hits - b.cache_hits
                );
                st.phase += 1;
                if st.phase >= names.len() {
                    std::process::exit(0);
                }
                // next step's action
                match st.phase {
                    1 | 3 | 6 => self.scale = 1.0,
                    _ => self.fit_pending = true,
                }
                if st.phase == 5 {
                    self.graph_ui.selected = id;
                    self.brush.on = true;
                }
                st.t0 = Instant::now();
                st.last_change = Instant::now();
                st.quiet = 0;
                st.base = life;
            }
        }
        // measurement: GEAR_COMP_TEST_BRUSH=<Cryptomatte node>: hover (10-15 s) then simulated painting
        // (15-25 s), duration of each frame; result on stderr, then Gear Comp closes
        if let Ok(target) = std::env::var("GEAR_COMP_TEST_BRUSH") {
            use std::sync::Mutex;
            static LAST: Mutex<Option<Instant>> = Mutex::new(None);
            static HOVER: Mutex<Vec<f64>> = Mutex::new(Vec::new());
            static PAINT: Mutex<Vec<f64>> = Mutex::new(Vec::new());
            static T0: Mutex<Option<f64>> = Mutex::new(None);
            let ctx = root.ctx().clone();
            let abs = ctx.input(|i| i.time);
            // time counted from the end of startup
            let now = abs - *T0.lock().unwrap().get_or_insert(abs);
            ctx.request_repaint();
            let dt = LAST.lock().unwrap().replace(Instant::now()).map(|l| l.elapsed().as_secs_f64() * 1e3);
            let id = self.engine.graph.ids().find(|&i| self.engine.graph.get(i).is_some_and(|n| n.name == target));
            if (8.0..10.0).contains(&now) {
                self.graph_ui.selected = id;
                self.graph_ui.selection = id.into_iter().collect();
                self.brush.on = true;
                if std::env::var_os("GEAR_COMP_PAINT_ONLY").is_some() {
                    self.engine.paint_only = id;
                }
            } else if (10.0..15.0).contains(&now) {
                if let Some(d) = dt { HOVER.lock().unwrap().push(d); }
            } else if (15.0..25.0).contains(&now) {
                if let Some(d) = dt { PAINT.lock().unwrap().push(d); }
                self.brush.stroking = true;
                TEST_STROKE.store(true, std::sync::atomic::Ordering::Relaxed);
                let (w, h) = self.graph_ui.viewed.map(|v| self.engine.graph.size(v, &self.engine.sources)).unwrap_or((1000, 1000));
                let a = (now - 15.0) as f32 * 1.5;
                let pt = [w as f32 * (0.5 + 0.25 * a.cos()), h as f32 * (0.5 + 0.25 * a.sin())];
                let first = PAINT.lock().unwrap().len() <= 1;
                let st = adam_engine::Stroke { add: true, radius: 150.0, hardness: 0.6, opacity: 1.0, flow: 1.0, spacing: 0.25, points: vec![pt] };
                match id.and_then(|i| self.engine.graph.get_mut(i)).map(|n| &mut n.kind) {
                    Some(NodeKind::Cryptomatte { strokes, .. }) => {
                        if first || strokes.is_empty() {
                            strokes.push(st);
                        } else if let Some(s) = strokes.last_mut() {
                            s.points.push(pt);
                        }
                    }
                    Some(NodeKind::RotoPaint { strokes }) => {
                        if first || strokes.is_empty() {
                            strokes.push(adam_engine::PaintStroke { tool: adam_engine::PaintTool::Paint, stroke: st, color: [1.0, 0.2, 0.1, 1.0], offset: [0.0, 0.0], lifetime: Lifetime::All, effect: 0.0 });
                        } else if let Some(s) = strokes.last_mut() {
                            s.stroke.points.push(pt);
                        }
                    }
                    _ => {}
                }
            } else if now >= 25.0 {
                let stat = |v: &Vec<f64>| {
                    let mut s = v.clone();
                    s.sort_by(|a, b| a.total_cmp(b));
                    let avg = s.iter().sum::<f64>() / s.len().max(1) as f64;
                    let p95 = s.get(s.len() * 95 / 100).copied().unwrap_or(0.0);
                    format!("{} frames, mean {avg:.1} ms, p95 {p95:.1} ms, max {:.1} ms", s.len(), s.last().copied().unwrap_or(0.0))
                };
                note!("MEASURE hover: {}", stat(&HOVER.lock().unwrap()));
                note!("MEASURE paint: {}", stat(&PAINT.lock().unwrap()));
                std::process::exit(0);
            }
        }
        self.preload_new_sources();
        self.render_queue_tick(root.ctx());
        self.groups_tick(root.ctx());
        if let Some((at, w)) = self.cache_note.take() {
            if root.ctx().input(|i| i.time) >= at {
                self.message = w;
            } else {
                root.ctx().request_repaint_after(std::time::Duration::from_millis(500));
                self.cache_note = Some((at, w));
            }
        }
        // the detached windows stay drawn (frozen) under these screens: a window not drawn for a
        // frame is closed by egui and opened again, which flashed it on each change of node
        if self.opening.is_some() || self.render_run.is_some() {
            // the window's close button during a screen: the same question as at any other time,
            // on the screen itself (changes not saved, the render in progress); with nothing at
            // stake the window closes at once. Drawn before the screen, so that its Enter and
            // Esc are consumed before the render screen looks for its own Esc
            let ctx = root.ctx().clone();
            self.close_request(&ctx);
            self.confirm_dialog(&ctx);
        }
        // the loading screen once the interface's capture is in hand (until then the interface
        // stays drawn: the capture is of the next frame, see `backdrop_ready`)
        let ctx = root.ctx().clone();
        if self.opening.as_mut().is_some_and(|j| j.backdrop_ready(&ctx)) {
            self.open_frame(root);
            self.detached_windows(&root.ctx().clone(), true);
            return;
        }
        if self.render_run.is_some() {
            self.render_frame(root);
            self.detached_windows(&root.ctx().clone(), true);
            return;
        }
        self.track_step(root.ctx());
        self.cam_solve_poll(root.ctx());
        self.matte_step(root.ctx());
        self.caus_poll();
        self.follow_data_inputs();
        // a capture changes nothing in the scene: no backup written because of it
        if !self.capturing() {
            self.backup_tick(root.ctx().input(|i| i.time));
        }
        // for Writes: scene name ({vers}) and viewer transform ("like the viewer")
        self.engine.scene_name = self.graph_path.as_ref().map(|p| p.to_string_lossy().to_string()).unwrap_or_default();
        self.engine.viewer_ocio = Some(match self.display_mode {
            2 => (self.ocio_display.clone(), self.ocio_view.clone()),
            1 => (adam_render::icc::SRGB_TEXTURE.to_string(), String::new()),
            _ => (String::new(), String::new()),
        });
        // new render on disk? (every 3 s, each Read; the disk is asked on a thread of its own: a
        // share that answers slowly held the window)
        let now = root.ctx().input(|i| i.time);
        self.play_auto_update(now);
        self.read_changes_poll(root.ctx());
        let threads_left = std::sync::Arc::strong_count(&self.reload_threads) - 1;
        if now - self.reload_check_at > 3.0 && self.timeline.playing == 0 && self.reload_probe.is_none() && threads_left < 2 {
            self.reload_check_at = now;
            let g = &self.engine.graph;
            let probes: Vec<(u64, adam_engine::ReadDiskProbe)> = g
                .ids()
                .filter(|r| !self.changed_reads.contains(r))
                .filter_map(|r| {
                    let n = g.get(r).filter(|n| matches!(n.kind, NodeKind::Read { .. }))?;
                    Some((n.uid, self.engine.read_disk_probe(r)?))
                })
                .collect();
            if !probes.is_empty() {
                let (tx, rx) = std::sync::mpsc::channel();
                let session = self.engine.scene_session;
                let running = self.reload_threads.clone();
                let started = std::thread::Builder::new().name("read-changes".into()).spawn(move || {
                    let _running = running;
                    let changed = probes.into_iter().filter(|(_, p)| p.changed()).collect();
                    let _ = tx.send((session, changed));
                });
                if started.is_ok() {
                    self.reload_probe = Some((rx, now));
                }
            }
        }
        // GEAR_COMP_CAUS_TEST=<node>: "From render" then "Bake" at startup (tests)
        if let Some(name) = std::env::var_os("GEAR_COMP_CAUS_TEST") {
            static ONCE: std::sync::Once = std::sync::Once::new();
            let name = name.to_string_lossy().to_string();
            let found = self.engine.graph.ids().find(|&i| self.engine.graph.get(i).map(|n| n.name == name).unwrap_or(false));
            if let Some(id) = found {
                ONCE.call_once(|| {
                    self.caus_act(id, CausAction::FromRender);
                    trace(&format!("caustics test: {}", self.message));
                    self.caus_act(id, CausAction::Bake);
                    trace(&format!("caustics test: {}", self.message));
                });
            }
            if self.caus_runner.busy() {
                trace(&format!("caustics test: {:.0} % {}", self.caus_runner.progress.0 * 100.0, self.caus_runner.progress.1));
            }
            static LAST: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
            if let Ok(mut last) = LAST.lock() {
                if *last != self.message {
                    *last = self.message.clone();
                    trace(&format!("caustics test, message: {}", self.message));
                }
            }
        }
        // timeline visible only when the graph reads a sequence
        // sequences are prepared at the displayed level (proxies from half resolution)
        let work = self.play_level_now().max(1);
        if work != self.work_level {
            if self.work_level != u32::MAX {
                let freed = self.engine.keep_level(work);
                if freed > 0 {
                    note!("working resolution {} → {}: {:.1} GB of cache freed", self.work_level, work, freed as f64 / (1u64 << 30) as f64);
                }
            }
            self.work_level = work;
        }
        self.engine.view_level = work;
        self.engine.raw_full = self.play_level_now() == 0;
        // paused and idle for 1 s: the whole clip is prepared in the background; the slightest action
        // (click, key, wheel) brings read-ahead decoding back to the following frames
        let ctx = root.ctx().clone();
        let now = ctx.input(|i| i.time);
        if ctx.input(|i| i.pointer.any_down() || i.events.iter().any(|e| matches!(e, egui::Event::Key { .. } | egui::Event::Text(_) | egui::Event::MouseWheel { .. }))) {
            self.last_touch = now;
        }
        let fill_now = self.prefs.fill_cache_paused && self.timeline.playing == 0 && now - self.last_touch > 1.0 && self.tl_range.is_some();
        if fill_now != self.engine.fill_all {
            self.engine.fill_all = fill_now;
            self.engine.prefetch_videos(self.engine.graph.frame);
        }
        if !fill_now && self.prefs.fill_cache_paused && self.timeline.playing == 0 && self.tl_range.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(1100));
        }
        // sequence decoding only if the displayed branch reads one
        let seq_branch = self.graph_ui.viewed.map(|v| self.engine.seq_dependent().contains(&v)).unwrap_or(false);
        // the timeline follows the displayed node: the range of the sequences / clips it reads, otherwise
        // that of all sequences in the graph (two clips of different lengths: the
        // shorter one no longer stays frozen on its last frame while the other plays)
        self.tl_range = match self.graph_ui.viewed.and_then(|v| self.engine.frame_range_of(v)) {
            Some(r) => Some(r),
            None => self.engine.frame_range(),
        };
        self.has_seq = self.tl_range.is_some();
        // animation without sequence: timeline over the animation range (1-100 by default)
        if self.tl_range.is_none() && self.engine.graph.has_anim() {
            let r = self.engine.graph.anim_range.unwrap_or((1, 100));
            self.tl_range = Some(r);
            if self.engine.graph.frame < r.0 || self.engine.graph.frame > r.1 {
                self.engine.set_frame(r.0);
            }
        }
        if let Some(range) = self.tl_range {
            if self.engine.graph.fps <= 0.0 {
                self.engine.graph.fps = self.prefs.default_fps;
            }
            let (a, b) = self.engine.graph.in_out.unwrap_or(range);
            let mut f = self.engine.graph.frame;
            // a capture asks for its frames itself, one at a time (not on the clock)
            let capture_frame = self.capture_frame();
            // playback: the next frame is shown only if already decoded (RAM cache);
            // otherwise wait without freezing the UI, like a buffering video player
            if let Some(nf) = if capture_frame.is_some() { None } else { self.timeline.tick(f, (a, b), self.engine.graph.fps) } {
                if !self.has_seq || self.engine.frame_is_ready(nf) {
                    f = nf;
                } else {
                    self.timeline.wait();
                    self.timeline.buffering = true;
                }
            } else if self.timeline.playing == 0 {
                self.timeline.buffering = false;
            }
            let over = root
                .ctx()
                .pointer_hover_pos()
                .zip(self.viewer_rect)
                .map(|(p, r)| r.expand2(egui::vec2(0.0, timeline::HEIGHT)).contains(p))
                .unwrap_or(false);
            let typing = graph_ui::text_field_focused(root.ctx()) || pipette_get(root.ctx()) != 0;
            // in / out points: from anywhere in the window, not only over the viewer; except while
            // typing, and except over the node graph when a node creation shortcut uses their keys
            let km = keys::keymap();
            let graph_takes = root.ctx().pointer_hover_pos().is_some_and(|p| self.graph_ui.last_rect.contains(p))
                && self.graph_ui.node_keys.values().filter_map(|k| keys::Combo::parse(k)).any(|c| [Act::InPoint, Act::OutPoint, Act::ClearInOut].iter().any(|a| km.fires(*a, &c)));
            if !typing && !graph_takes {
                // the frame the user sees marked: playing, the one on screen (not the next one,
                // chosen this pass); stopped, the one under the timeline's cursor, even while a
                // heavy clip has not shown it yet (the previous image is still on screen)
                let mark = if self.timeline.playing != 0 { self.engine.graph.frame } else { self.tl_pending.unwrap_or(f) };
                let mut io = self.engine.graph.in_out;
                if timeline::Timeline::in_out_keys(root.ctx(), mark, range, &mut io) {
                    self.engine.graph.in_out = io;
                }
            }
            if over && !typing {
                let mut io = self.engine.graph.in_out;
                if let Some(nf) = self.timeline.keys(root.ctx(), f, range, &mut io, self.prefs.viewer2d.skip_frames as i32) {
                    f = nf;
                }
                self.engine.graph.in_out = io;
            }
            if let Some(cf) = capture_frame {
                f = cf;
            }
            // always resync (undo, new Read…): sequence Reads follow the frame
            if f != self.engine.graph.frame {
                self.timeline.buffering = false;
            }
            // frame not yet decoded (scrub, jump): keep the displayed frame and preloading
            // handles it first — the UI never freezes on network reads (a capture's frames
            // outside the range are the scene's to show, as a render's are)
            let target = if capture_frame.is_some() { f } else { f.clamp(range.0, range.1) };
            if target != self.engine.graph.frame {
                self.goto_frame(target);
            } else {
                self.engine.set_frame(target);
            }
            if let Some(p) = self.tl_pending {
                if self.engine.frame_is_ready(p) || !seq_branch {
                    self.engine.set_frame(p);
                    self.tl_pending = None;
                } else {
                    // still not ready after half a second: the read-ahead plan is sent again (a
                    // frame that lost its "ready" mark is only looked at again then; the
                    // playhead does not move while it waits)
                    thread_local!(static WAIT: std::cell::Cell<(i32, f64)> = const { std::cell::Cell::new((i32::MIN, 0.0)) });
                    let now = root.ctx().input(|i| i.time);
                    let (wf, t0) = WAIT.with(|w| w.get());
                    if wf != p {
                        WAIT.with(|w| w.set((p, now)));
                    } else if now - t0 > 0.5 {
                        WAIT.with(|w| w.set((p, now)));
                        self.prefetch_at = None;
                    }
                    root.ctx().request_repaint_after(std::time::Duration::from_millis(100));
                }
            }
            // preloading: up to 48 frames in playback direction (in RAM), and the local
            // copy of the whole sequence (in / out first, from the playhead)
            let dir = if self.timeline.playing < 0 { -1i8 } else { 1 };
            let cur = self.tl_pending.unwrap_or(self.engine.graph.frame);
            let names = self.engine.prefetch_plan(&[cur]).into_iter().flat_map(|p| p.1).collect::<Vec<_>>();
            // a node's thumbnail waits for its sequence (not displayed): its frame decoded too
            let thumbs_wait = self.thumbs.waiting && self.timeline.playing == 0;
            // Starting playback can expand the window without moving the playhead.
            let (window, ahead) = read_ahead(self.timeline.playing != 0, adam_engine::seq::ram_usage().1, adam_engine::seq::mirror_enabled);
            let key = {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                let mut sorted = names.clone();
                sorted.sort();
                (sorted, range, self.engine.graph.in_out, self.want_full, seq_branch, thumbs_wait, window, ahead).hash(&mut h);
                (cur, dir, h.finish())
            };
            if self.prefetch_at != Some(key) {
                self.prefetch_at = Some(key);
                let (ia, ib) = self.engine.graph.in_out.unwrap_or(range);
                let mut all = if ahead { read_ahead_order(cur, dir, (ia, ib)) } else { Vec::new() };
                let ram = if seq_branch && window > 1 {
                    self.engine.prefetch_plan(&all[..window.min(all.len())])
                } else if seq_branch || thumbs_wait {
                    // A paused seek can be outside In / Out. Use the actual frame even then.
                    self.engine.prefetch_plan(&[cur])
                } else {
                    Vec::new()
                };
                // the In / Out range stays in RAM: the frames beyond it never push it out
                let in_out = self.engine.graph.in_out;
                let keep: Vec<String> = if ahead && in_out.is_some() { self.engine.prefetch_plan(&all).into_iter().map(|p| p.0).collect() } else { Vec::new() };
                adam_engine::seq::ram_keep(&keep, in_out);
                let copy = if ahead {
                    let room = READ_AHEAD_LIST.saturating_sub(all.len());
                    all.extend((range.0..ia).chain(ib.saturating_add(1)..=range.1).take(room));
                    self.engine.prefetch_plan(&all)
                } else {
                    Vec::new()
                };
                // full resolution: only the displayed frame, zoomed in and stopped (priority)
                let full = if self.want_full && seq_branch { self.engine.prefetch_plan(&[cur]) } else { Vec::new() };
                let _ = self.prefetch_tx.send(PrefetchPlan { full, ram, copy, decode: seq_branch || thumbs_wait });
            }
        } else {
            self.timeline.playing = 0;
            // no timeline (a still image, nothing animated): a capture's frames set as they are
            if let Some(cf) = self.capture_frame().filter(|&cf| cf != self.engine.graph.frame) {
                self.engine.set_frame(cf);
            }
            if self.prefetch_at.take().is_some() {
                let _ = self.prefetch_tx.send(PrefetchPlan::default());
            }
        }
        let ctx = root.ctx().clone();
        let ctx = &ctx;
        self.frame_ms = ctx.input(|i| i.stable_dt) * 1000.0;

        // layers available on the viewed node
        let layers = match self.graph_ui.viewed {
            Some(id) => self.engine.graph.layers(id, &self.engine.sources),
            None => vec![],
        };
        if !layers.iter().any(|l| l.name == self.layer) {
            self.layer = RGBA.to_string();
        }

        // the Assistant: a panel at the window's right edge (its button in the top bar), no longer a
        // tab; a layout saved with an Assistant tab gives it up and opens the panel instead
        if let Some(tp) = self.dock.find_tab(&Tab::Assistant) {
            self.dock.remove_tab(tp);
            self.set_assistant_open(true);
        }
        if self.detached.iter().any(|d| d.has(Tab::Assistant)) {
            self.undetach(Tab::Assistant);
            self.set_assistant_open(true);
        }
        // band 1, the window's title bar, across the whole window (the designer, 18/11)
        self.menu_bar(root);
        // the scenes' keys (Ctrl+T, Ctrl+W, Ctrl+PageDown / PageUp, Ctrl+Shift+N, Ctrl+Alt+`)
        self.handle_scene_keys(ctx);
        if self.assistant.prefs.panel_open {
            // a card on the ground, `gap` under the title bar and from the cards on its left
            // (whose own `edge` is on that side), `edge` from the window's edges (Gear: 360 wide)
            let look = crate::gear_theme::look();
            let left = (look.gap - look.edge).max(0.0);
            let outer = egui::Frame::NONE.fill(look.pal.ground).inner_margin(egui::Margin { left: left as i8, right: look.edge as i8, top: look.gap as i8, bottom: look.edge as i8 });
            egui::Panel::right("assistant_panel").frame(outer).show_separator_line(false).default_size(360.0 + left + look.edge).min_size(260.0).resizable(true).show(root, |ui| {
                egui::Frame::NONE.fill(look.pal.surface).corner_radius(look.radius_card).inner_margin(12).show(ui, |ui| {
                    ui.set_min_size(ui.available_size());
                    self.assistant_tab(ui);
                });
            });
        }
        // the open scenes' tabs, above the panels
        self.scene_tab_strip(root);
        // Adam Corpo: synchronization, locks (before the graph and the panel)
        #[cfg(feature = "corpo")]
        {
            let now = ctx.input(|i| i.time);
            // GEAR_COMP_CORPO_JOIN=address|name|code: joins the session at startup (tests)
            if let Some(v) = std::env::var("GEAR_COMP_CORPO_JOIN").ok().filter(|_| !self.corpo.active()) {
                static TRIED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !TRIED.swap(true, std::sync::atomic::Ordering::SeqCst) {
                    let mut f = v.splitn(3, '|');
                    let (addr, user, key) = (f.next().unwrap_or(""), f.next().unwrap_or("test"), f.next().unwrap_or(""));
                    if let Err(e) = self.corpo.join(addr, user, key, &self.engine) {
                        self.message = format!("Studio: {e}");
                    }
                }
            }
            // in session, Gear Comp reads messages even when nobody touches the mouse
            if self.corpo.active() {
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
            }
            // GEAR_COMP_CORPO_TEST_RENAME=name: renames the first Read after 15 s (tests)
            if let (Ok(name), true) = (std::env::var("GEAR_COMP_CORPO_TEST_RENAME"), now > 15.0) {
                static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !DONE.swap(true, std::sync::atomic::Ordering::SeqCst) {
                    let id = self.engine.graph.ids().find(|&i| matches!(self.engine.graph.get(i).map(|n| &n.kind), Some(NodeKind::Read { .. })));
                    if let Some(n) = id.and_then(|i| self.engine.graph.get_mut(i)) {
                        n.name = name;
                    }
                }
            }
            for m in self.corpo.tick(&mut self.engine, now) {
                self.message = m;
            }
            if self.corpo.reset {
                self.corpo.reset = false;
                self.graph_ui.selection.clear();
                self.graph_ui.selected = None;
                // the viewer is personal: the received scene shows its last node, framed
                if self.engine.graph.viewed().is_none() {
                    let last = self.engine.graph.ids().last();
                    self.engine.graph.set_viewed(last);
                }
                self.graph_ui.viewed = self.engine.graph.viewed();
                self.graph_ui.frame_all();
                self.fit_pending = !self.viewer_zoom.lock;
                // the reference scene is on the server: Ctrl+S saves a copy elsewhere
                self.graph_path = None;
            }
            self.graph_ui.locked = self.corpo.locked(&self.engine);
            self.graph_ui.shot_tags = self.corpo.shot_tags(&self.engine);
            self.corpo_dialogs(ctx);
        }
        self.lightmix_frame(ctx);
        if !graph_ui::text_field_focused(ctx) {
            // Brush shortcuts:
            //   B brush · E remove (mask eraser) · X swap add / remove · D default add
            //   [ ] size · Shift+[ Shift+] hardness ±25 % · 1..9, 0 opacity 10..100 % (two quick digits: 45 %)
            //   Shift+click: straight line · Alt+right-drag: size (horizontal) and hardness (vertical) · Ctrl+Z undo
            let over_viewer = ctx.pointer_hover_pos().zip(self.viewer_rect).map(|(p, r)| r.contains(p)).unwrap_or(false);
            let crypto_selected =
                matches!(self.graph_ui.selected.and_then(|s| self.engine.graph.get(s)).map(|n| &n.kind), Some(NodeKind::Cryptomatte { .. }));
            let rpaint_selected =
                matches!(self.graph_ui.selected.and_then(|s| self.engine.graph.get(s)).map(|n| &n.kind), Some(NodeKind::RotoPaint { .. }));
            let mask_selected = matches!(self.graph_ui.selected.and_then(|s| self.engine.graph.get(s)).map(|n| &n.kind), Some(NodeKind::Mask(_)));
            let matte_selected = matches!(self.graph_ui.selected.and_then(|s| self.engine.graph.get(s)).map(|n| &n.kind), Some(NodeKind::Matte(_)));
            // Brush mask: same shortcuts as the Cryptomatte mask brush
            let crypto_selected = crypto_selected || (mask_selected && self.mask_tool == 2) || matte_selected;
            let brush_keys = self.brush.on && (crypto_selected || rpaint_selected) && over_viewer;
            self.graph_ui.paint_keys = brush_keys;
            let (b, e, x, d, lb, rb, shift, undo, digits) = ctx.input(|i| {
                let plain = !i.modifiers.ctrl && !i.modifiers.alt && !i.modifiers.command;
                let nums = [
                    egui::Key::Num0,
                    egui::Key::Num1,
                    egui::Key::Num2,
                    egui::Key::Num3,
                    egui::Key::Num4,
                    egui::Key::Num5,
                    egui::Key::Num6,
                    egui::Key::Num7,
                    egui::Key::Num8,
                    egui::Key::Num9,
                ];
                let digit = nums.iter().position(|k| i.key_pressed(*k)).map(|v| v as u32);
                (
                    keys::pressed(i, Act::BrushToggle),
                    keys::pressed(i, Act::BrushEraser),
                    keys::pressed(i, Act::BrushSwap),
                    keys::pressed(i, Act::BrushAdd),
                    keys::pressed(i, Act::BrushSmaller),
                    keys::pressed(i, Act::BrushBigger),
                    i.modifiers.shift,
                    keys::pressed(i, Act::Undo) && history_keys_allowed(i),
                    if plain && !i.modifiers.shift { digit } else { None },
                )
            });
            // over the viewer, D picks a RotoPaint's dodge / burn, brush on or off: the graph
            // does not take it to disable the node then
            if rpaint_selected && over_viewer && ctx.input(|i| keys::pressed(i, Act::PaintDodgeBurn)) {
                self.graph_ui.paint_keys = true;
            }
            // the Viewer context of the shortcuts: the mouse over the image in 2D (over the 3D
            // view, the 3D view's own keys are read instead)
            let over_image = over_viewer && self.view3d.is_none();
            // Alt+A: builds the base tree under the selected Read (or the last Read in the graph)
            if ctx.input(|i| keys::pressed(i, Act::Recompose)) {
                self.request_recompose();
            }
            // Alt+L: Light Mixer under the selected Read; \ compares it with the original render
            if ctx.input(|i| keys::pressed(i, Act::LightMixer)) {
                self.request_light_mix();
            }
            if b {
                self.brush.on = !self.brush.on;
            }
            // Esc: leaves "paint on image" (all brush tools), except during text entry or the
            // picker (which takes Esc for itself); consumed, so that it closes no window
            if self.brush.on && pipette_get(ctx) == 0 && !guide_ui::was_typing(ctx) && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
                self.brush.on = false;
                self.brush.stroking = false;
            }
            // Mask: W magic wand, P pen, B brush
            if mask_selected && over_image {
                let (w_key, p_key, m_key, shift_m) = ctx.input(|i| {
                    (keys::pressed(i, Act::MaskWand), keys::pressed(i, Act::MaskPen), keys::pressed(i, Act::MaskRect), keys::pressed(i, Act::MaskShape))
                });
                // M: rectangle selection; Shift+M: rectangle → ellipse → lasso
                if m_key && self.view3d.is_none() {
                    self.mask_tool = 3;
                    self.brush.on = false;
                }
                if shift_m && self.view3d.is_none() {
                    self.mask_tool = if (3..5).contains(&self.mask_tool) { self.mask_tool + 1 } else { 3 };
                    self.brush.on = false;
                }
                if w_key {
                    self.mask_tool = 0;
                    self.brush.on = false;
                }
                if p_key {
                    self.mask_tool = 1;
                    self.brush.on = false;
                }
                if b {
                    self.mask_tool = 2;
                    self.brush.on = true;
                }
            }
            // E: brush eraser, only with a paintable node (on a Roto, E = feather)
            if e && (crypto_selected || rpaint_selected) {
                self.brush.on = true;
                self.brush.add = false;
            }
            // a viewer key (X over the node graph opens its command box; with a RotoPaint selected, X is its blur / sharpen / smear)
            if x && over_viewer && !rpaint_selected {
                self.brush.add = !self.brush.add;
                self.matte.refine_brush = false;
            }
            // Matte: R refine (the colours decide where it paints), D / E back to add / remove
            if matte_selected && over_image {
                let r_key = ctx.input(|i| keys::pressed(i, Act::MatteRefine));
                if r_key {
                    self.brush.on = true;
                    self.matte.refine_brush = true;
                }
                if d || e {
                    self.matte.refine_brush = false;
                }
            }
            // RotoPaint: B brush, S clone, E eraser
            // (wherever the mouse is: the selected node is enough); over the
            // viewer, D dodge / burn, X blur / sharpen / smear, S the active tool's next mode,
            // T the clone's onion skin (paint_tools.rs)
            if rpaint_selected && !crate::graph_ui::text_field_focused(ctx) {
                if b && self.brush.tool != PaintTool::Paint {
                    self.brush.on = true;
                    self.brush.tool = PaintTool::Paint;
                }
                if e {
                    self.brush.on = true;
                    self.brush.tool = PaintTool::Reveal;
                }
                if let Some(m) = paint_tools::handle_rotopaint_keys(ctx, over_viewer, &mut self.brush.tool, &mut self.brush.on, &mut self.brush.extras) {
                    self.message = m;
                }
            }
            if d && brush_keys {
                self.brush.add = true;
            }
            if lb {
                if shift {
                    self.brush.hardness = (self.brush.hardness - 0.25).max(0.0);
                } else {
                    self.brush.size = (self.brush.size - brush_step(self.brush.size - 0.5)).max(1.0);
                }
            }
            if rb {
                if shift {
                    self.brush.hardness = (self.brush.hardness + 0.25).min(1.0);
                } else {
                    self.brush.size = (self.brush.size + brush_step(self.brush.size)).min(5000.0);
                }
            }
            if let (Some(v), true) = (digits, brush_keys) {
                let now = ctx.input(|i| i.time);
                let pct = match self.brush.digit {
                    Some((first, t)) if now - t < 0.6 => {
                        self.brush.digit = None;
                        first * 10 + v
                    }
                    _ => {
                        self.brush.digit = Some((v, now));
                        if v == 0 {
                            100
                        } else {
                            v * 10
                        }
                    }
                };
                self.brush.opacity = (pct.max(1) as f32 / 100.0).min(1.0);
            }
            let redo = ctx.input(|i| keys::pressed(i, Act::Redo) && history_keys_allowed(i));
            let undo = undo && !redo;
            if undo {
                self.undo_step();
            }
            if redo {
                self.redo_step();
            }
        }
        if self.lut_dirty {
            self.bake_lut();
        }
        {
            let dv = if self.ocio.is_some() { Some((self.ocio_display.clone(), self.ocio_view.clone())) } else { None };
            trace("thumbnails");
            // (not while the displayed node is being cached: they would decode on the UI thread)
            if self.timeline.playing == 0 && self.render_run.is_none() && !self.caching_pending() && !self.fine.working() {
                let at_work = ctx.input(|i| i.pointer.any_down() || i.time - self.last_touch < 0.4);
                self.thumbs.update(ctx, &mut self.engine, self.ocio.as_ref(), dv.as_ref().map(|(d, v)| (d.as_str(), v.as_str())), 3, at_work);
                // a thumbnail waiting for its frame: looked at again once it is decoded
                if self.thumbs.more {
                    ctx.request_repaint();
                } else if self.thumbs.waiting || self.thumbs.later {
                    ctx.request_repaint_after(std::time::Duration::from_millis(250));
                }
            }
        }
        // Python scripts: the host's answers, agents' run_python, events (their tool calls run below)
        self.scripts_frame(ctx);
        // assistant: answer arrived, tools to run on the scene
        // one undo step per answer of the assistant, per burst of external agents' calls
        if self.assistant.poll() || self.assistant.live_burst_ended() {
            self.graph_ui.acted = true;
        }
        self.assistant.live_tick();
        if self.assistant.follow_addon_commands() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        // an outside agent typing a request (assistant_send): the panel opens
        if std::mem::take(&mut self.assistant.open_request) {
            self.set_assistant_open(true);
        }
        if self.assistant.busy() || self.assistant.live_waiting() || self.scripts.has_calls() {
            self.assistant_run();
        }
        if self.assistant.busy() || self.assistant.prefs.live {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        if let Some(p) = self.agent_open.take() {
            self.ask(menus::Pending::OpenPath(p), ctx);
        }
        self.import_frame(ctx);
        self.viewer_settings_window(ctx);
        self.guide_window(ctx);
        guide_ui::paint_flash(ctx);
        viewer_drag::paint(ctx);
        if let Some(read) = self.recompose_request.take() {
            let layers = self.engine.graph.layers(read, &self.engine.sources);
            let crypto = self.engine.graph.source_of(read).and_then(|s| self.engine.sources.get(s)).map(|s| s.crypto.clone()).unwrap_or_default();
            match self.engine.graph.build_recompose_with(read, &layers, &crypto) {
                Some((fin, lobes, extras)) => {
                    self.engine.graph.set_viewed(Some(fin));
                    self.graph_ui.selected = Some(fin);
                    self.graph_ui.selection = [fin].into_iter().collect();
                    let msg = fill(t("Recompose: lobes {} + {}"), &[&lobes.join(", "), &extras.join(", ")]);
                    // lobe layers decoded under the loading screen
                    match self.engine.graph.source_of(read) {
                        Some(src) => {
                            let file = Path::new(&self.engine.sources[src].name).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                            self.opening = Some(opening::OpenJob::preload(fill(t("Recompose: loading the lobes of {}"), &[&file]), vec![src], Some(msg)));
                        }
                        None => self.message = msg,
                    }
                }
                None => self.message = t("Recompose: no complete lobe (direct / indirect / albedo) in this Read").into(),
            }
        }
        // the AI's results are written next to the scene: an untitled one is saved first (its
        // dialog), else the click seemed to do nothing (the message went by under the image)
        // the bars under the nodes computing in the background, gathered again every frame
        self.graph_ui.ai_progress.clear();
        // every node computing in the background: its bar under it, as the Add-on Tasks'
        self.push_node_progress();
        self.follow_workflows(root.ctx());
        // Render > Send to farm…: the scene's file, if it has one, and its unsaved changes
        let (scene, modified) = (self.graph_path.as_ref().map(|p| p.to_string_lossy().to_string()), self.modified());
        if let Some(q) = self.farm.ui(root.ctx(), &self.engine, scene.as_deref(), modified) {
            if self.prefs.farm_queue != q {
                self.prefs.farm_queue = q;
                self.prefs.save();
            }
        }
        // an agent's render: checked again here, its Writes start right below
        if let Some((id, background)) = self.agent_render.take() {
            self.start_agent_render(id, background);
        }
        if let Some(ids) = self.bg_render_request.take() {
            self.start_background_renders(ids);
        }
        if let Some(id) = self.render_request.take() {
            self.render_refused = None;
            let frame = self.engine.graph.frame;
            let (first, last, seq) = self.render_range(id);
            self.timeline.play(0);
            let name = self.engine.graph.get(id).map(|n| n.name.clone()).unwrap_or_default();
            let skip_existing = self.engine.graph.get(id).is_some_and(|n| adam_render::farm::skips_existing(&n.kind));
            adam_core::session_log::line("render", &format!("{name} started, frames {first}-{last}"));
            self.scripts.emit("render_started", serde_json::json!({"write": name, "first": first, "last": last}));
            self.render_run = Some(RenderRun {
                id,
                name,
                first,
                cur: first,
                last,
                back: frame,
                seq,
                task: None,
                writing: false,
                t0: std::time::Instant::now(),
                path: String::new(),
                last_stats: String::new(),
                sink: adam_render::OutputSink::new(),
                skip_existing,
                skipped: 0,
                started_unix: unix_now(),
                published: None,
            });
        }
        if let Some(n) = self.graph_ui.notice.take() {
            self.message = n;
        }
        // a Python line typed in the graph's command box (X): run like the Script Editor's code
        if let Some(code) = self.graph_ui.nav.script_request.take() {
            self.scripts.run_editor(&code, 1);
        }
        if let Some((id, mask)) = self.graph_ui.view_request.take() {
            if !self.engine.graph.set_viewed(Some(id)) {
                self.message = fill(t("Input {} locked (right-click to unlock)"), &[&(self.engine.graph.viewer_active + 1)]);
            }
            self.graph_ui.viewed = Some(id);
            self.channel = if mask { 4 } else { 0 };
            self.layer = RGBA.to_string();
        }
        {
            let logs: Vec<String> = self.engine.sources.iter().flat_map(|s| s.log.lock().unwrap().clone()).collect();
            if logs.len() > self.log_seen {
                self.message = logs.last().cloned().unwrap_or_default();
                self.log_seen = logs.len();
            }
        }
        // message: shown anew for 4 s at the bottom of the image when technical info is hidden
        if self.message != self.msg_seen {
            self.log_status();
            self.msg_seen = self.message.clone();
            self.msg_at = root.ctx().input(|i| i.time);
        }
        let show_status = self.prefs.show_status;
        if show_status {
            egui::Panel::bottom("msg").show(root, |ui| {
                ui.add(egui::Label::new(crate::i18n::t_dyn(&self.message)).truncate());
            });
            egui::Panel::bottom("status").show(root, |ui| {
            let st = self.engine.stats;
            let (ram_used, ram_budget) = adam_engine::seq::ram_usage();
            let seq_ram = if self.has_seq { fill(t(" | sequences in memory {} / {} GB"), &[&format!("{:.1}", ram_used as f64 / (1u64 << 30) as f64), &(ram_budget >> 30)]) } else { String::new() };
            ui.add(egui::Label::new(fill(
                t("{} | {} | eval {} ms: {} tiles, {} dispatches, {} jobs, {} uploads, {} hits, {} evictions{} | pool {}/{} slots ({} MB){}"),
                &[
                    &self.backend,
                    &self.adapter,
                    &format!("{:.1}", self.eval_ms),
                    &self.last_tiles,
                    &st.dispatches,
                    &st.jobs,
                    &st.uploads,
                    &st.cache_hits,
                    &st.evictions,
                    &if st.out_of_memory > 0 { fill(t(", {} MISSING"), &[&st.out_of_memory]) } else { String::new() },
                    &self.engine.used_slots(),
                    &self.engine.slots,
                    &format!("{:.0}", self.engine.used_slots() as f64 * adam_engine::SLOT_BYTES as f64 / 1e6),
                    &seq_ram,
                ],
            )).truncate());
        });
        }
        // sizes relative to the screen (laptop, 4K, ultra-wide…); everything stays resizable

        // the viewers' lot: the current viewer, the open panels, its keys
        self.viewers_frame_start();
        self.panels_frame();
        self.handle_viewers_keys(ctx);
        // dockable windows (egui_dock): tabs to drag, split, make floating;
        // proportions follow the window size
        self.open_tabs = Tab::ALL.into_iter().filter(|t| self.dock.find_tab(t).is_some()).collect();
        let mut dock = std::mem::replace(&mut self.dock, egui_dock::DockState::new(vec![]));
        fit_histogram(&mut dock);
        hide_timeline(&mut dock, self.tl_range.is_none() && self.max_restore.is_none(), &mut self.timeline_hidden, self.prefs.timeline_h);
        fit_timeline(&mut dock, self.prefs.timeline_h);
        let fractions_before = split_fractions(&dock);
        self.timeline_prepare();
        if self.column_fit {
            self.column_fit = !fit_column(&mut dock, 420.0);
        }
        // the windows as cards on the ground (Gear step 2): shadows under last frame's places
        let mut card_actions: Vec<(CardAction, egui_dock::NodePath, Tab)> = Vec::new();
        let cards: Vec<egui::Rect> = dock.iter_leaves().map(|(_, l)| l.rect).filter(|r| r.is_positive()).collect();
        egui::CentralPanel::default().frame(egui::Frame::NONE.fill(crate::gear_theme::look().pal.ground)).show(root, |ui| {
            crate::theme::card_shadows(ui.painter(), &cards);
            // the cards `gap` under the title bar, the ground showing between (the designer, 18/11)
            let mut style = crate::theme::dock_style(ui.style());
            // the + right after the tabs (not at the end of the bar)
            style.buttons.add_tab_align = egui_dock::TabAddAlign::Left;
            // a hidden tab bar (the timeline card) shows nothing, not even its little triangle
            style.buttons.show_tab_bar_size = 0.0;
            style.buttons.show_tab_bar_color = egui::Color32::TRANSPARENT;
            style.buttons.show_tab_bar_active_color = egui::Color32::TRANSPARENT;
            egui_dock::DockArea::new(&mut dock)
                .style(style)
                .hidable_tab_bars(true)
                .show_leaf_collapse_buttons(false)
                .show_leaf_close_all_buttons(false)
                .show_close_buttons(false)
                .show_add_buttons(true)
                .show_add_popup(true)
                .show_inside(ui, &mut Tabs { app: self, in_window: None });
            crate::theme::card_rims(ui.painter(), &cards);
            // the gaps as handles: their thread, the smallest sizes, a double-click back
            if let Some(h) = dock_gaps(ui, &mut dock, &fractions_before, &self.workspace, self.prefs.timeline_h) {
                self.prefs.timeline_h = h;
                self.prefs.save();
            }
            // card headers: a grip left of the tabs; detach, maximise, close (the active tab) on the right
            let muted = crate::gear_theme::look().pal.ink_muted;
            for (path, leaf) in dock.iter_leaves() {
                let Some(&tab) = leaf.tabs.get(leaf.active.0) else { continue };
                if leaf.tab_bar_hidden || !leaf.rect.is_positive() {
                    continue;
                }
                let bar = egui::Rect::from_min_max(leaf.rect.min, egui::pos2(leaf.rect.max.x, leaf.viewport.min.y));
                let grip = egui::Rect::from_center_size(egui::pos2(bar.left() + 17.0, bar.center().y), egui::vec2(10.0, 14.0));
                crate::icons::paint(ui.painter(), grip, "grip", muted, muted);
                ui.interact(grip, egui::Id::new(("card_grip", path)), egui::Sense::hover()).on_hover_text(t("Drag the tabs to move the window"));
                let mut x = bar.right() - 10.0;
                for (icon, tip, what) in [("fermer", t("Close this window"), CardAction::Close), ("agrandir", t("Maximize (again: back to the layout)"), CardAction::Maximize), ("detacher", t("Detach into its own window"), CardAction::Detach)] {
                    let r = egui::Rect::from_min_max(egui::pos2(x - 24.0, bar.center().y - 12.0), egui::pos2(x, bar.center().y + 12.0));
                    x -= 26.0;
                    let size = if icon == "fermer" { 11.0 } else { 14.0 };
                    if ui.scope_builder(egui::UiBuilder::new().max_rect(r), |ui| crate::icons::button(ui, icon, size, tip)).inner.clicked() {
                        card_actions.push((what, path, tab));
                    }
                }
            }
        });
        for (what, path, tab) in card_actions {
            match what {
                CardAction::Close => {
                    if let Some(tp) = dock.find_tab(&tab) {
                        dock.remove_tab(tp);
                    }
                }
                CardAction::Detach => self.detach_request = Some(tab),
                CardAction::Maximize => match self.max_restore.take() {
                    Some(before) => dock = before,
                    None => {
                        let _ = path;
                        self.max_restore = Some(dock.clone());
                        dock = egui_dock::DockState::new(vec![tab]);
                    }
                },
            }
        }
        // right-click in the empty part of a tab bar (right of the tabs): windows menu
        if ctx.input(|i| i.pointer.secondary_clicked()) {
            if let Some(p) = ctx.input(|i| i.pointer.interact_pos()) {
                for (path, leaf) in dock.iter_leaves() {
                    let bar = egui::Rect::from_min_max(leaf.rect.min, egui::pos2(leaf.rect.max.x, leaf.viewport.min.y));
                    if !bar.contains(p) || leaf.tab_bar_hidden {
                        continue;
                    }
                    // width taken by the tabs (text + margins + close cross), then the + button
                    let tabs_w: f32 = leaf
                        .tabs
                        .iter()
                        .map(|t| ctx.fonts_mut(|f| f.layout_no_wrap(t.label().to_string(), egui::FontId::proportional(14.0), egui::Color32::WHITE).size().x) + 34.0)
                        .sum::<f32>()
                        + 28.0;
                    if p.x > bar.min.x + tabs_w {
                        self.bar_menu = Some((path, p));
                    }
                }
            }
        }
        if let Some((path, at)) = self.bar_menu {
            let mut close = false;
            let inner = egui::Area::new(egui::Id::new("bar_menu")).fixed_pos(at).order(egui::Order::Foreground).show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    close = self.window_menu(ui, path);
                });
            });
            let outside = ctx.input(|i| i.pointer.any_pressed() && i.pointer.interact_pos().is_some_and(|p| !inner.response.rect.contains(p)));
            if close || outside || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.bar_menu = None;
            }
        }
        // window requested in a slot: moved if it is elsewhere, taken out of a
        // separate window if needed, added to this slot
        if let Some((path, tab)) = if self.dock_add_in.is_none() { self.dock_add.take() } else { None } {
            let target = dock.iter_leaves().find(|(p, _)| *p == path).map(|(_, l)| l.rect);
            self.detached.retain(|d| d.tab != tab);
            if let Some(tp) = dock.find_tab(&tab) {
                dock.remove_tab(tp);
            }
            // the slot found again by its position (indices may shift after a removal)
            let dest = target.and_then(|r| dock.iter_leaves().find(|(_, l)| l.rect == r).map(|(p, _)| p));
            match dest {
                Some(p) => {
                    dock.set_focused_node_and_surface(p);
                    dock.push_to_focused_leaf(tab);
                }
                None => dock.push_to_first_leaf(tab),
            }
        }
        self.dock = dock;
        for a in std::mem::take(&mut self.ws_actions) {
            match a {
                WsAction::Apply(n) => self.apply_workspace(&n),
                WsAction::Save(n) => self.save_workspace(&n),
                WsAction::Delete(n) => {
                    self.delete_workspace(&n);
                    self.workspace = BUILTIN_WORKSPACES[0].to_string();
                }
            }
        }
        trace("dock done");
        self.detached_windows(ctx, false);
        trace("detached windows");
        self.floating_panels(ctx);
        self.broadcast_window(ctx);
        self.flipbook_frame(ctx);
        self.workspace_dialog(ctx);
        self.save_layout(ctx);
        trace("layout saved");
        // Kernel nodes linked to a file follow it (each change its own step in the history)
        if crate::kernel_ui::poll_linked(ctx, &mut self.engine.graph) {
            self.graph_ui.acted = true;
        }
        // what the add-ons' panels ask; a change made with the mouse still down belongs to the
        // step its release makes
        if self.addon_panels_tick(ctx) && !ctx.input(|i| i.pointer.any_down()) {
            self.graph_ui.acted = true;
        }
        self.addons_menu_tick(ctx);
        // knob expression editor (before the history: its Apply is an action of this frame)
        crate::anim_ui::expr_window(ctx, &mut self.engine.graph);
        self.handle_dopesheet_keys(ctx);
        // a Light Mix connected without lights: filled in the same history step as the connection
        self.lightmix_autofill();
        // a Cryptomatte without a layer: the first one of its source, so that it shows at once
        self.crypto_autofill();
        // history: a snapshot when an action ends (mouse released, key, drop)
        let acted = std::mem::take(&mut self.graph_ui.acted)
            || ctx.input(|i| {
            i.pointer.any_released()
                || !i.raw.dropped_files.is_empty()
                || i.events.iter().any(|e| matches!(e, egui::Event::Key { pressed: true, .. }))
        });
        if acted || self.snapshot.is_empty() {
            self.catch_up_snapshot();
        }
        trace("history");
        self.dialogs(ctx);
        self.close_others_step(ctx);
        self.paint_pane_ring(ctx);

        // GEAR_COMP_OPEN=<scene>: opens this scene from Gear Comp, once started (loading screen
        // tests), at the same point of the frame as the Open menu (after the windows)
        if let Some(p) = std::env::var_os("GEAR_COMP_OPEN").filter(|_| ctx.input(|i| i.time) > 2.0) {
            static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !DONE.swap(true, std::sync::atomic::Ordering::SeqCst) {
                self.open_scene(PathBuf::from(p));
            }
        }
        // loading screen requested during this frame (menu, Open dialog, dropped file…):
        // the captured UI serves as its background
        if let Some(j) = self.opening.as_mut() {
            j.request_backdrop(ctx);
        } else if self.engine.sources.len() > self.known_sources {
            // files loaded during this frame: their loading screen starts at the next one
            crate::opening::shoot_ahead(ctx);
        }
        // --play started, the capture's next step (after the viewer: it says whether its frame is complete)
        self.capture_pass(ctx);
        trace("end of the frame");
        // GEAR_COMP_TEST_TWEAK: viewer tiles overwritten by another computation of the same frame
        // (thumbnails, histogram…) before the display draws them
        if let Some((slots, sums)) = TWEAK_SEEN.with(|t| t.borrow_mut().take()) {
            let now: Vec<u64> = self.engine.read_tiles_half(&slots).iter().map(|w| words_sum(w)).collect();
            let changed = now.iter().zip(&sums).filter(|(a, b)| a != b).count();
            diag_line(&format!("   end of frame: {changed} of the {} viewer tiles changed since computed", slots.len()));
        }
        // capped continuous refresh (≈ 120 fps) while something moves; mouse and keyboard, for
        // their part, redraw immediately. Idle (2 s without input or work), 10 refreshes a second
        // are enough to follow background jobs: an empty scene took a whole processor core.
        let now = ctx.input(|i| i.time);
        let busy = std::mem::take(&mut self.viewer_worked)
            || self.timeline.playing != 0
            || self.render_run.is_some()
            || self.opening.is_some()
            || self.caching_wait.is_some()
            || self.caching_pending()
            || self.fine.working()
            // an OpenFX frame rendering in the background, or nodes waiting for the plug-ins'
            // scan: shown as soon as they come
            || self.engine.ofx_busy()
            || ctx.input(|i| i.pointer.is_moving() || i.pointer.any_down() || !i.events.is_empty());
        if busy {
            self.last_busy = now;
        }
        let idle = now - self.last_busy.max(self.last_touch) > 2.0;
        ctx.request_repaint_after(std::time::Duration::from_millis(if idle { 100 } else { 8 }));
        no_grab_cursor(ctx);
    }
}

/// The program's icon on its windows (taskbar, Alt+Tab), from `assets/icon.png`
/// (`tools/make_icon.py`); the executable carries the same one (build.rs).
fn window_icon() -> std::sync::Arc<egui::IconData> {
    static ICON: std::sync::OnceLock<std::sync::Arc<egui::IconData>> = std::sync::OnceLock::new();
    ICON.get_or_init(|| {
        let dec = png::Decoder::new(std::io::Cursor::new(include_bytes!("../assets/icon.png")));
        let icon = dec.read_info().ok().and_then(|mut r| {
            let mut buf = vec![0; r.output_buffer_size()?];
            let info = r.next_frame(&mut buf).ok()?;
            (info.color_type == png::ColorType::Rgba).then(|| egui::IconData { rgba: buf[..info.buffer_size()].to_vec(), width: info.width, height: info.height })
        });
        std::sync::Arc::new(icon.unwrap_or_default())
    })
    .clone()
}

/// --home: this run's settings, data and caches all under `home` (adam_core::platform reads
/// GEAR_COMP_HOME), and the cache folders the environment may name for the user's own sessions left
/// aside (the settings of the isolated session give their own).
fn start_isolated(home: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(home).map_err(|e| anyhow::anyhow!("--home {}: {e}", home.display()))?;
    let home = std::path::absolute(home)?;
    std::env::set_var("GEAR_COMP_HOME", &home);
    for v in ["GEAR_COMP_CACHE", "GEAR_COMP_SEQ_CACHE", "GEAR_COMP_NODE_CACHE"] {
        std::env::remove_var(v);
    }
    Ok(())
}

/// The file given on the command line that could not be opened, and why: shown in the empty viewer.
static STARTUP_ERROR: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// The window leaves the terminal it was started from: closing the terminal or Ctrl+C in it must not end Gear Comp.
/// The standard handles that were the console's are emptied (the ones sent to a file or a pipe stay): their numbers
/// can be given to another file later, which would then receive what is printed.
fn leave_console() {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::System::Console::{
            FreeConsole, GetConsoleMode, GetStdHandle, SetStdHandle, CONSOLE_MODE, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE,
        };
        // SAFETY: plain queries and changes of this process's own console and handles, before any thread starts
        unsafe {
            let console = [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE]
                .map(|id| (id, GetStdHandle(id).is_ok_and(|h| GetConsoleMode(h, &mut CONSOLE_MODE::default()).is_ok())));
            let _ = FreeConsole();
            for (id, _) in console.into_iter().filter(|(_, c)| *c) {
                let _ = SetStdHandle(id, HANDLE::default());
            }
        }
    }
}

pub fn run(args: &[String]) -> anyhow::Result<()> {
    // The launch options before anything else (gear-comp --help): --home moves every folder of
    // this run, so nothing may be read or written before it is applied.
    let launch = match capture::parse(args) {
        Ok(l) => l,
        Err(e) => {
            note!("gear-comp: {e}");
            std::process::exit(2);
        }
    };
    if launch.help {
        say!("{}", capture::help_text());
        return Ok(());
    }
    if launch.rest.first().is_some_and(|s| capture::HEADLESS_MODES.contains(&s.as_str())) {
        HEADLESS.store(true, std::sync::atomic::Ordering::Relaxed);
    } else {
        leave_console();
    }
    if let Some(home) = &launch.home {
        start_isolated(home)?;
    }
    // First of all: the data folder is closed to other accounts before anything is read or written in it
    // (--call, --mcp, --agent included), an old assistant.json a previous version left readable too.
    let _ = adam_core::platform::make_private_dir(&adam_core::platform::data_dir());
    // the program's name, then what the launch options left (the file to open, or a mode and its own arguments)
    let args: Vec<String> = std::env::args().take(1).chain(launch.rest.iter().cloned()).collect();
    // Linux: X11 (XWayland under a Wayland desktop) unless GEAR_COMP_WAYLAND=1. Under Wayland the
    // window toolkit receives no dropped files and cannot move the pointer or place windows,
    // which the graph, the sliders and the detached panels rely on. Done before any thread starts.
    #[cfg(all(unix, not(target_os = "macos")))]
    if std::env::var_os("DISPLAY").is_some() && std::env::var_os("GEAR_COMP_WAYLAND").is_none_or(|v| v != "1") {
        std::env::remove_var("WAYLAND_DISPLAY");
    }
    let t0 = Instant::now();
    install_crash_report();
    trace("startup: reading the source");
    // preferences (caches, memory) before any read
    let user_prefs = prefs::Prefs::load();
    shortcuts::install(&user_prefs.shortcut_keys);
    user_prefs.export_env();
    // GEAR_COMP_LANG=fr|en: forced language (tests), otherwise the one from Settings
    i18n::set_language(&std::env::var("GEAR_COMP_LANG").unwrap_or_else(|_| user_prefs.language.clone()));
    // gear-comp --agent scene.gcomp script.json: agent tools replayed without a window
    if args.get(1).map(String::as_str) == Some("--agent") {
        return agent_cli::run(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("--agent-chat") {
        return agent_cli::run_chat(&args[2..]);
    }
    // gear-comp --mcp-relay: the MCP server Claude Code starts for the assistant; --mcp: the
    // same for any MCP client, on the open Gear Comp that lets external agents in
    if matches!(args.get(1).map(String::as_str), Some("--mcp-relay" | "--mcp")) {
        return cli_assistant::relay_main();
    }
    // gear-comp --call <tool> [json]: one tool on the open Gear Comp (scripts, agents without MCP)
    if args.get(1).map(String::as_str) == Some("--call") {
        return cli_assistant::call_main(&args[2..]);
    }
    // session log of the day (Help > Open log folder): startup, status messages, read errors,
    // renders, crash reports
    let log_file = adam_core::session_log::init(&adam_core::session_log::log_dir());
    adam_core::session_log::line(
        "start",
        &format!("Gear Comp {} on {} {}, arguments {:?}, log {}", env!("CARGO_PKG_VERSION"), std::env::consts::OS, std::env::consts::ARCH, &args[1..], log_file.display()),
    );
    // OpenFX plug-ins: the folders scanned on a thread of their own, each plug-in described in a
    // separate process (gear-comp-ofx-host beside the program), never loaded here
    ofx_ui::start_scan();
    // A review score is separate from the graph. The viewer stays untitled and
    // the mixer closes without changing the image document.
    let mut arg = args.get(1).cloned();
    let mut open_error = None;
    let mut score_mixer = None;
    if arg.as_ref().is_some_and(|s| s.to_ascii_lowercase().ends_with(".json")) {
        let path = arg.take().unwrap();
        match score_mixer::Mixer::open(PathBuf::from(&path)) {
            Ok(mixer) => score_mixer = Some(mixer),
            Err(e) => {
                let msg = fill(t("Cannot open {}: {}"), &[&path, &format!("{e:#}")]);
                let _ = STARTUP_ERROR.set(msg.clone());
                open_error = Some(msg);
            }
        }
    }
    let is_scene = arg.as_deref().is_some_and(|a| {
        let p = Path::new(a);
        adam_core::scene::is_scene(p) || sam::is_sam(p) || p.extension().is_some_and(|e| e.eq_ignore_ascii_case("ron"))
    });
    // A file that cannot be read (truncated, not an image) opens an empty scene with the reason in the
    // message line: returned as an error, it closed the program before its window showed, with nothing
    // on screen to say why (double-clicking a damaged EXR in Explorer, say).
    // A clip given at start: its Read is made once the engine is there, as for a clip dropped in the graph
    // (read as an EXR, any clip was refused: "exr header: invalid").
    let mut start_clip: Option<PathBuf> = None;
    let source = match arg.as_deref() {
        Some("--synthetic") => {
            let dims = args.get(2).expect("--synthetic WxH");
            let (w, h) = dims.split_once('x').expect("WxH");
            Source::synthetic(w.parse()?, h.parse()?)
        }
        Some(a) if !is_scene => {
            let p = Path::new(a);
            let opened = if adam_engine::raw::is_raw_path(p) {
                // the engine's photosites at once; the Gear demosaicing follows on its own thread
                Source::open_raw(p)
            } else if adam_engine::image_io::is_image_path(p) {
                Source::open_image(p, None)
            } else if adam_engine::is_video_path(a) {
                adam_engine::clip_summary(a).map(|_| {
                    start_clip = Some(p.to_path_buf());
                    Source::synthetic(64, 64)
                })
            } else {
                Source::open_exr(p, DiskCache::from_env())
            };
            opened.unwrap_or_else(|e| {
                adam_core::session_log::line("read", &format!("{a}: {e:#}"));
                let msg = fill(t("Cannot open {}: {}"), &[&a, &crate::i18n::t_dyn(&format!("{e:#}"))]);
                let _ = STARTUP_ERROR.set(msg.clone());
                open_error = Some(msg);
                Source::synthetic(64, 64)
            })
        }
        _ => Source::synthetic(64, 64),
    };
    let demo = arg.is_some() && !is_scene && open_error.is_none() && start_clip.is_none();
    note!(
        "source {}: {}x{}, {} layers, headers in {:.3} s",
        source.name,
        source.width,
        source.height,
        source.layers.len(),
        t0.elapsed().as_secs_f64()
    );

    let mut setup = WgpuSetupCreateNew::without_display_handle();
    setup.instance_descriptor.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12);
    setup.power_preference = wgpu::PowerPreference::HighPerformance;
    // the shipped lavapipe among the adapters (no measurable cost at startup): a machine without
    // a card opens on it rather than on Microsoft's WARP, and Settings > Run on the processor
    // (GEAR_COMP_GPU=cpu) picks it
    adam_engine::soft_gpu::register();
    let want_cpu = adam_engine::soft_gpu::asked(None);
    setup.native_adapter_selector = Some(Arc::new(move |adapters: &[wgpu::Adapter], surface: Option<&wgpu::Surface<'_>>| pick_adapter(adapters, surface, want_cpu)));
    setup.device_descriptor = Arc::new(|adapter: &wgpu::Adapter| wgpu::DeviceDescriptor {
        label: Some("adam device"),
        required_features: adam_engine::soft_gpu::device_features(adapter),
        required_limits: adapter.limits(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    });
    let options = eframe::NativeOptions {
        viewport: background::main_window(
            egui::ViewportBuilder::default()
                .with_inner_size(splash::SIZE)
                .with_decorations(false)
                .with_drag_and_drop(true)
                .with_title("Gear Comp")
                // (Linux: the menu entry it belongs to, gear-comp.desktop)
                .with_app_id("gear-comp")
                .with_icon(window_icon()),
        ),
        // display without waiting for vsync: with a detached window (Node Graph on a 2nd screen),
        // each window waited for its sync, two waits per frame (≈ 33 ms at 60 Hz);
        // GEAR_COMP_VSYNC=1 restores the wait
        wgpu_options: WgpuConfiguration {
            wgpu_setup: WgpuSetup::CreateNew(setup),
            surface: egui_wgpu::SurfaceConfig {
                present_mode: if std::env::var_os("GEAR_COMP_VSYNC").is_some() { wgpu::PresentMode::AutoVsync } else { wgpu::PresentMode::AutoNoVsync },
                desired_maximum_frame_latency: Some(1),
            },
            ..Default::default()
        },
        // (behind the others: made off screen, then placed by the first startup frame)
        centered: !background::behind(),
        ..Default::default()
    };

    // GEAR_COMP_GRAPH: open a graph other than the one next to the source (tests)
    let graph_path: Option<PathBuf> = std::env::var_os("GEAR_COMP_GRAPH").map(PathBuf::from).or_else(|| match arg.as_deref() {
        Some(a) if is_scene => Some(PathBuf::from(a)),
        // a file that could not be opened: an untitled scene, as without a file (not one saved
        // as "synthetic_64x64.gcomp" in the working folder)
        Some(a) if a != "--synthetic" && open_error.is_none() => Some(graph_path_for(if start_clip.is_some() { Path::new(a) } else { Path::new(&source.name) })),
        _ => None,
    });
    // the path names a scene to open, not where the scene of the image given would be saved
    let scene_asked = std::env::var_os("GEAR_COMP_GRAPH").is_some() || is_scene;
    let source = Arc::new(std::sync::Mutex::new(Some(source)));
    // --play, --capture: acted on once the window is up
    let launched = capture::Live::new(&launch);
    trace("source read, opening the window");
    eframe::run_native(
        "Gear Comp",
        options,
        Box::new(move |cc| {
            theme::apply(&cc.egui_ctx);
            let rs = cc.wgpu_render_state.as_ref().expect("wgpu render state");
            let info = rs.adapter.get_info();
            let source = source.lock().unwrap().take().unwrap();

            // the engine records the device's errors and loss (gpu_lost.rs shows them)
            let (pool, pool_note) = session_pool(&info);
            let mut engine = Engine::new(rs.device.clone(), rs.queue.clone(), pool);
            engine.ram_headroom = Some(ram_headroom);
            // a RAW's demosaicing on a thread of its own: the window stays live meanwhile
            engine.set_raw_async(true);
            engine.view_scoped = true;
            // OpenFX plug-ins render on worker threads: the window never waits for one
            engine.ofx_async = true;
            crate::ofx_ui::repaint_on_scan(&cc.egui_ctx);
            engine.sources.push(source);
            // an image opened from the command line (a file dropped on the exe, "Open with"): a
            // Read of it and nothing else, shown as it is
            if demo {
                let r = engine.graph.add("Read1", NodeKind::read(0, String::new()), vec![], [40.0, 10.0]);
                // a camera RAW: the Read develops it
                engine.settle_raw_read(r, false);
            }
            // a clip opened from the command line: a Read of it, as when it is dropped in the graph
            if let Some(clip) = &start_clip {
                match engine.read_file(clip) {
                    Ok((src, keep)) => {
                        let name = clip.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "Read1".into());
                        let id = engine.graph.add(&name, NodeKind::read(src, keep), vec![], [40.0, 10.0]);
                        // shown as a player shows it
                        engine.settle_display_space(id);
                    }
                    Err(e) => {
                        adam_core::session_log::line("read", &format!("{}: {e:#}", clip.display()));
                        let _ = STARTUP_ERROR.set(fill(t("Cannot open {}: {}"), &[&clip.display(), &crate::i18n::t_dyn(&format!("{e:#}"))]));
                    }
                }
            }
            note!(
                "GPU {} ({:?}): pool {} slots ({} MB)",
                info.name,
                info.backend,
                engine.slots,
                engine.slots as u64 * adam_engine::SLOT_BYTES / 1024 / 1024
            );
            // the colour management in place is for the log; only its absence is worth a word
            // (the first status message, and the console)
            let mut ocio_msg = String::new();
            let ocio = match adam_ocio::open_default(None) {
                Ok(o) => Some(o),
                Err(e) => {
                    ocio_msg = fill(t("Colour management unavailable: the OCIO configuration could not be read ({}). Images are shown in sRGB."), &[&e]);
                    note!("{ocio_msg}");
                    None
                }
            };
            adam_core::session_log::line("start", &format!("GPU {} ({:?}, driver {} {})", info.name, info.backend, info.driver, info.driver_info));
            adam_core::session_log::line("start", &ocio.as_ref().map_or_else(|| "OCIO unavailable".to_string(), |o| format!("OCIO config {} (scene_linear = {})", o.path, o.scene_linear)));
            let dv = ocio.as_ref().map(|o| o.default_display_view()).unwrap_or_default();
            let snap = engine.graph.to_ron_string();
            let viewed = engine
                .graph
                .ids()
                .find(|&i| {
                    let want = std::env::var("GEAR_COMP_VIEW").unwrap_or_else(|_| "Merge1".into());
                    engine.graph.get(i).map(|n| n.name == want).unwrap_or(false)
                })
                .or(engine.graph.ids().last());
            if engine.graph.viewed().is_none() {
                engine.graph.set_viewed(viewed);
            }
            let viewed_now = engine.graph.viewed();
            let res = GpuResources::new(&rs.device, rs.target_format, engine.pool_buffers(), engine.slots_per_buffer);
            rs.renderer.write().callback_resources.insert(res);
            let mut start_ws = load_layout();
            // the timeline is a card of its own since the Gear interface: given once to a layout
            // saved before (closed afterwards, it stays closed)
            let mut user_prefs = user_prefs;
            if !user_prefs.timeline_card {
                add_timeline(&mut start_ws.dock);
                user_prefs.timeline_card = true;
                user_prefs.save();
            }
            Ok(Box::new(App {
                engine,
                graph_ui: GraphUi::new(viewed_now),
                layer: RGBA.to_string(),
                view_x: 0.0,
                view_y: 0.0,
                scale: 1.0,
                exposure: 0.0,
                viewer_bg: load_viewer_bg(),
                channel: 0,
                display_mode: if ocio.is_some() { 2 } else { 1 },
                ocio_display: dv.0,
                ocio_view: dv.1,
                ocio,
                lut_dirty: true,
                lut_pending: None,
                graph_path: graph_path.clone(),
                groups_checked: 0.0,
                saved_snapshot: snap.clone(),
                prefs: user_prefs.clone(),
                dialogs: Default::default(),
                beta: Default::default(),
                boot: Some(splash::Boot::new(graph_path.clone(), scene_asked)),
                reveal_in: 0,
                caus_runner: Default::default(),
                changed_reads: Default::default(),
                write_folders: Default::default(),
                data_inputs: Default::default(),
                backup: backup::Timer::new(&snap),
                backup_offers: Vec::new(),
                cache_note: None,
                want_full: false,
                reload_check_at: 0.0,
                reload_probe: None,
                reload_threads: std::sync::Arc::new(()),
                msg_seen: String::new(),
                msg_at: -100.0,
                message: open_error.unwrap_or(ocio_msg),
                crypto_pick: false,
                crypto_pick_show: false,
                brush: Brush {
                    on: false,
                    add: true,
                    size: 120.0,
                    hardness: 0.6,
                    opacity: 1.0,
                    digit: None,
                    last_point: None,
                    resizing: false,
                    flow: 1.0,
                    preview_until: 0.0,
                    preview_at: None,
                    last_settings: [120.0, 0.6, 1.0, 1.0],
                    tool: PaintTool::Paint,
                    color: [1.0, 1.0, 1.0],
                    clone_src: None,
                    clone_off: None,
                    clone_hold: None,
                    stroking: false,
                    lifetime: Lifetime::All,
                    extras: Default::default(),
                },
                roto: Default::default(),
                pipette_pick: None,
                pipette_drag: None,
                pipette_last: None,
                pipette_owner: None,
                pix_at: None,
                pix_val: None,
                pix_t: 0.0,
                timeline: {
                    // GEAR_COMP_AUTOPLAY: playback right at opening (measurements)
                    let mut t = timeline::Timeline::default();
                    if std::env::var_os("GEAR_COMP_AUTOPLAY").is_some() {
                        t.play(1);
                    }
                    t
                },
                tl_range: None,
                has_seq: false,
                prefetch_tx: spawn_prefetch(),
                prefetch_at: None,
                render_run: None,
                tl_pending: None,
                ramp: Default::default(),
                vignette: Default::default(),
                geo: Default::default(),
                gridwarp: Default::default(),
                cornerpin: Default::default(),
                planar: Default::default(),
                camtrack: Default::default(),
                cam_solve: None,
                geo3d: Default::default(),
                view3d: None,
                view3d_keep: geo3d_ui::View3d { opts: user_prefs.view3d.clone(), ..Default::default() },
                tracker: Default::default(),
                measure: Default::default(),
                track_guide: Default::default(),
                matte: Default::default(),
                aicrypto: Default::default(),
                track_run: None,
                dock: start_ws.dock.clone(),
                dock_saved: String::new(),
                dock_check_at: 0.0,
                detached: start_ws.detached.clone(),
                detached_rects: Vec::new(),
                snap_grab: None,
                title_drag: None,
                title_last: Vec::new(),
                main_hwnd: 0,
                owned: Vec::new(),
                gather_windows: Vec::new(),
                detach_request: None,
                max_restore: None,
                // only a layout not saved yet (first start): a saved one keeps its widths
                column_fit: layout_path().is_none_or(|p| !p.exists()),
                timeline_hidden: None,
                dock_add: None,
                dock_add_in: None,
                snap_hint: None,
                bar_menu: None,
                open_tabs: Vec::new(),
                workspace: start_ws.name.clone(),
                user_workspaces: load_user_workspaces(),
                ws_dialog: None,
                ws_actions: Vec::new(),
                mask_tool: 0,
                marquee: None,
                annot: Default::default(),
                curves: Default::default(),
                dopesheet: Default::default(),
                opening: None,
                known_sources: usize::MAX,
                cache_viewed: None,
                computed_view: None,
                slow_view: false,
                computing_badge: false,
                fine: Default::default(),
                caching_wait: None,
                #[cfg(feature = "corpo")]
                corpo: Default::default(),
                rampp_drag: None,
                histogram: Default::default(),
                readback: Default::default(),
                scopes: Default::default(),
                review: Default::default(),
                score_mixer,
                compare: Default::default(),
                stereo: Default::default(),
                region: Default::default(),
                last_full: None,
                region_frozen: None,
                flare: Default::default(),
                viewer_rect: None,
                undo: Vec::new(),
                redo: Vec::new(),
                snapshot: snap,
                read_path_edit: String::new(),
                read_path_edit_for: None,
                recompose_request: None,
                exr_cam_reads: Default::default(),
                assistant: Default::default(),
                addons_ui: Default::default(),
                scripts: Default::default(),
                addon_panels: Default::default(),
                addons_menu: Default::default(),
                gpu: if adam_engine::soft_gpu::is_cpu(&info) {
                    gpu_lost::GpuWatch::without_card(pool_note)
                } else {
                    gpu_lost::GpuWatch::watching(&info.name, pool_note)
                },
                guide_seen: 0,
                guide_scroll: 0,
                agent_open: None,
                import_req: None,
                import_choice: None,
                importing: None,
                import_open: None,
                import_save_as: None,
                import_report: None,
                thumbs: thumbs::Thumbs::new(true),
                render_request: None,
                bg_render_request: None,
                agent_render: None,
                render_refused: None,
                render_queue: Default::default(),
                farm: Default::default(),
                render_lent: 0,
                log_seen: 0,
                fit_pending: true,
                had_image: false,
                viewer_zoom: Default::default(),
                backend: format!("{:?}", info.backend),
                adapter: info.name,
                frame_ms: 0.0,
                eval_ms: 0.0,
                last_level: 1,
                ram_check_t: 0.0,
                // GEAR_COMP_TEST_PROXY=1..3: proxy on from the start (test screenshots)
                proxy: std::env::var("GEAR_COMP_TEST_PROXY").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
                proxy_last: 1,
                play_auto: 1,
                play_auto_check: 0.0,
                play_was: false,
                work_level: u32::MAX,
                last_touch: 0.0,
                last_busy: 0.0,
                viewer_worked: false,
                last_tiles: 0,
                last_shown: None,
                last_viewer_rect: None,
                forward_keys: Vec::new(),
                forward_mods: false,
                viewers: Default::default(),
                panels: Default::default(),
                panels_front: None,
                flipbooks: Default::default(),
                scenes: Default::default(),
                close_others: None,
                v2d: Default::default(),
                launch: launched,
            }))

        }),
    )
    .map_err(|e| anyhow::anyhow!("eframe: {e}"))?;
    Ok(())
}

/// A brush stroke being drawn takes the point `ip` when it is far enough from its last one; a
/// stroke without any point (emptied meanwhile) takes nothing.
fn extend_stroke(pts: &mut Vec<[f32; 2]>, ip: [f32; 2], radius: f32) {
    let Some(&last) = pts.last() else { return };
    let d = ((ip[0] - last[0]).powi(2) + (ip[1] - last[1]).powi(2)).sqrt();
    if d > (radius * 0.05).max(0.5) {
        pts.push(ip);
    }
}

/// How long the disk is waited for when asked whether Reads changed (seconds): a share that does
/// not answer is given up, and the checks go on.
const READ_CHANGES_WAIT: f64 = 30.0;

/// An answer from a thread, waited for up to `limit` seconds after `asked_at`.
enum Waited<T> {
    Wait,
    GiveUp,
    Done(T),
}

fn wait_for<T>(rx: &std::sync::mpsc::Receiver<T>, asked_at: f64, now: f64, limit: f64) -> Waited<T> {
    match rx.try_recv() {
        Ok(r) => Waited::Done(r),
        Err(std::sync::mpsc::TryRecvError::Empty) if now - asked_at < limit => Waited::Wait,
        Err(_) => Waited::GiveUp,
    }
}

/// Undo and redo from the keyboard wait while a mouse button is held: in the middle of a drag (a
/// knob, a node, a stroke) the rest of the gesture went on changing the scene put back, and the
/// step it made was lost.
fn history_keys_allowed(i: &egui::InputState) -> bool {
    !i.pointer.any_down()
}

/// The scene asked for at start (`asked`) when its file is not there: None otherwise, and for the
/// path where the scene of an image given at start would be saved (not there until saved).
fn missing_start_scene(path: Option<&Path>, asked: bool) -> Option<&Path> {
    path.filter(|p| asked && !p.exists())
}

/// Keep using an image's existing graph beside it.
fn graph_path_for(source: &Path) -> PathBuf {
    let new = source.with_added_extension(adam_core::scene::EXT);
    let old = source.with_added_extension("adam.ron");
    if new.exists() || !old.exists() {
        new
    } else {
        old
    }
}

/// Knob: a slider that returns to its default value on double-click.
/// Brush tip in red, with its real profile (hardness) and dose (opacity × flow).
fn brush_preview(painter: &egui::Painter, c: egui::Pos2, r: f32, hardness: f32, dose: f32) {
    const RINGS: u32 = 48;
    const SEGS: u32 = 96;
    let col = |t: f32| {
        let a = adam_engine::dab_profile(t, hardness) * dose * 0.75;
        egui::Color32::from_rgba_unmultiplied(255, 20, 20, (a * 255.0).round() as u8)
    };
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(c, col(0.0));
    for i in 1..=RINGS {
        let t = i as f32 / RINGS as f32;
        for s in 0..SEGS {
            let ang = s as f32 / SEGS as f32 * std::f32::consts::TAU;
            mesh.colored_vertex(c + egui::vec2(ang.cos(), ang.sin()) * r * t, col(t));
        }
    }
    let ring = |i: u32, s: u32| 1 + (i - 1) * SEGS + s % SEGS;
    for s in 0..SEGS {
        mesh.add_triangle(0, ring(1, s), ring(1, s + 1));
    }
    for i in 1..RINGS {
        for s in 0..SEGS {
            let (a, b, c2, d) = (ring(i, s), ring(i, s + 1), ring(i + 1, s), ring(i + 1, s + 1));
            mesh.add_triangle(a, b, c2);
            mesh.add_triangle(b, d, c2);
        }
    }
    painter.add(egui::Shape::mesh(mesh));
}

/// Flare panel: optics (presets), view, rig, lens, then each element.
fn flare_panel(ui: &mut egui::Ui, fp: &mut adam_engine::FlareParams, size: (u32, u32)) {
    use adam_engine::{FlareParams, FLARE_PRESETS};
    let d = FlareParams::default();
    // settings kept when switching optics: the rig (A / B), the view, the mask / mix
    let with_rig = |src: &FlareParams, name: &str| {
        let mut p = FlareParams::preset(name);
        (p.hotspot, p.aim, p.view, p.mix, p.mask_invert, p.star_model, p.flare_enable, p.veil_enable) =
            (src.hotspot, src.aim, src.view, src.mix, src.mask_invert, src.star_model, src.flare_enable, src.veil_enable);
        p.optic = name.to_string();
        p
    };
    let label = if fp.optic.is_empty() {
        t("Choose…").to_string()
    } else if with_rig(fp, &fp.optic) != *fp {
        fill(t("{} (modified)"), &[&fp.optic])
    } else {
        fp.optic.clone()
    };
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "optics");
        crate::combo::show(ui, egui::ComboBox::from_id_salt("flare_optics").selected_text(label), |ui| {
            for name in FLARE_PRESETS {
                if crate::combo::label(ui, fp.optic == name, name) {
                    *fp = with_rig(fp, name);
                }
            }
        });
    });
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "view");
        for (k, name) in FLARE_VIEW_LABELS.iter().enumerate() {
            ui.selectable_value(&mut fp.view, k as u32, t(*name));
        }
    });
    ui.horizontal(|ui| {
        ui.checkbox(&mut fp.flare_enable, "flare");
        crate::guide_ui::checkbox(ui, &mut fp.veil_enable, "veil");
    });
    let sec = |ui: &mut egui::Ui, title: &str, open: bool, body: &mut dyn FnMut(&mut egui::Ui)| {
        crate::theme::section(ui, title, open, |ui| body(ui));
    };
    sec(ui, t("Rig (A = source, B = optical center)"), true, &mut |ui| {
        ui.weak(t("On the image: drag A or B · Shift+click places A · Ctrl+click places B"));
        let (w, h) = (size.0.max(1) as f32, size.1.max(1) as f32);
        let (a, b) = (fp.hotspot, fp.aim);
        knob(ui, &mut fp.hotspot[0], 0.0..=w, "A x", a[0]);
        knob(ui, &mut fp.hotspot[1], 0.0..=h, "A y", a[1]);
        knob(ui, &mut fp.aim[0], 0.0..=w, "B x", b[0]);
        knob(ui, &mut fp.aim[1], 0.0..=h, "B y", b[1]);
        if crate::guide_ui::button(ui, "B at image center").clicked() {
            fp.aim = [w * 0.5, h * 0.5];
        }
        knob(ui, &mut fp.brightness, 0.0..=4.0, "Brightness", d.brightness);
        knob(ui, &mut fp.scale, 0.1..=4.0, "Scale", d.scale);
        ui.horizontal(|ui| {
            ui.label("Tint");
            crate::color_picker::rgb_button_pip(ui, &mut fp.tint, PIP_FLARE_TINT);
        });
    });
    sec(ui, t("Lens"), true, &mut |ui| {
        let mut seed = fp.lens_seed as f32;
        knob(ui, &mut seed, 1.0..=99.0, "Variant (seed)", 1.0);
        fp.lens_seed = seed.round().clamp(1.0, 99.0) as i32;
        knob(ui, &mut fp.coating_q, 0.0..=2.0, "Coating", d.coating_q);
        knob(ui, &mut fp.fstop, 1.4..=22.0, "f-stop", d.fstop);
        let mut bl = fp.blades as f32;
        knob(ui, &mut bl, 4.0..=16.0, "Iris blades", 9.0);
        fp.blades = bl.round().clamp(4.0, 16.0) as i32;
        knob(ui, &mut fp.blade_round, 0.0..=1.0, "Blade curvature", d.blade_round);
        knob(ui, &mut fp.iris_rot, -180.0..=180.0, "Iris rotation", d.iris_rot);
        knob(ui, &mut fp.ana_squeeze, 1.0..=2.0, "Anamorphic squeeze", d.ana_squeeze);
    });
    sec(ui, t("Auto intensity"), false, &mut |ui| {
        knob(ui, &mut fp.auto_amount, 0.0..=1.0, "Auto-intensity", d.auto_amount);
        knob(ui, &mut fp.auto_radius, 1.0..=100.0, "Sample radius", d.auto_radius);
        knob(ui, &mut fp.auto_ref, 0.01..=4.0, "Reference luma", d.auto_ref);
    });
    sec(ui, "Core", false, &mut |ui| {
        knob(ui, &mut fp.core_int, 0.0..=2.0, "Intensity", d.core_int);
        knob(ui, &mut fp.core_size, 0.0..=10.0, "Size", d.core_size);
        knob(ui, &mut fp.core_halo, 0.0..=2.0, "Halo", d.core_halo);
    });
    sec(ui, "Starburst", false, &mut |ui| {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut fp.star_model, 0, "Diffraction (FFT)");
            ui.selectable_value(&mut fp.star_model, 1, t("Procedural"));
        });
        knob(ui, &mut fp.star_int, 0.0..=2.0, "Intensity", d.star_int);
        knob(ui, &mut fp.star_length, 0.0..=100.0, "Length", d.star_length);
        knob(ui, &mut fp.dirt_int, 0.0..=1.0, "Dirt spikes", d.dirt_int);
    });
    sec(ui, t("Ghosts"), false, &mut |ui| {
        let mut gc = fp.ghost_count as f32;
        knob(ui, &mut gc, 0.0..=64.0, "Count", 28.0);
        fp.ghost_count = gc.round().clamp(0.0, 64.0) as i32;
        knob(ui, &mut fp.ghost_int, 0.0..=3.0, "Energy", d.ghost_int);
        knob(ui, &mut fp.ghost_size, 0.0..=15.0, "Size", d.ghost_size);
        knob(ui, &mut fp.ghost_spread, 0.0..=3.0, "Spread", d.ghost_spread);
        knob(ui, &mut fp.ghost_disp, 0.0..=2.0, "Dispersion", d.ghost_disp);
        knob(ui, &mut fp.ghost_ring, 0.0..=1.0, "Edge ringing", d.ghost_ring);
    });
    sec(ui, "Halo", false, &mut |ui| {
        knob(ui, &mut fp.halo_int, 0.0..=2.0, "Intensity", d.halo_int);
        knob(ui, &mut fp.halo_radius, 0.0..=60.0, "Radius", d.halo_radius);
        knob(ui, &mut fp.halo_thick, 0.0..=20.0, "Thickness", d.halo_thick);
        ui.horizontal(|ui| {
            ui.label("Tint");
            crate::color_picker::rgb_button_pip(ui, &mut fp.halo_tint, PIP_FLARE_HALO);
        });
        knob(ui, &mut fp.halo_spectrum, 0.0..=1.0, t("Spectrum (rainbow)"), d.halo_spectrum);
    });
    sec(ui, t("Corona"), false, &mut |ui| {
        knob(ui, &mut fp.corona_int, 0.0..=2.0, "Intensity", d.corona_int);
        knob(ui, &mut fp.corona_length, 0.0..=40.0, "Length", d.corona_length);
        let mut cd = fp.corona_density as f32;
        knob(ui, &mut cd, 16.0..=400.0, "Density", 150.0);
        fp.corona_density = cd.round().clamp(16.0, 400.0) as i32;
    });
    sec(ui, t("Streak (stylized)"), false, &mut |ui| {
        knob(ui, &mut fp.streak_int, 0.0..=2.0, "Intensity", d.streak_int);
        knob(ui, &mut fp.streak_length, 0.0..=150.0, "Length", d.streak_length);
        knob(ui, &mut fp.streak_thick, 0.0..=10.0, "Thickness", d.streak_thick);
        ui.horizontal(|ui| {
            ui.label("Tint");
            crate::color_picker::rgb_button_pip(ui, &mut fp.streak_tint, PIP_FLARE_STREAK);
        });
    });
    sec(ui, t("Veil"), false, &mut |ui| {
        knob(ui, &mut fp.veil_int, 0.0..=4.0, "Intensity", d.veil_int);
        knob(ui, &mut fp.veil_size, 0.5..=20.0, "Size", d.veil_size);
        knob(ui, &mut fp.veil_falloff, 0.0..=1.0, "Falloff", d.veil_falloff);
        ui.horizontal(|ui| {
            ui.label("Tint");
            crate::color_picker::rgb_button_pip(ui, &mut fp.veil_tint, PIP_FLARE_VEIL);
        });
    });
    sec(ui, "Mask & Mix", true, &mut |ui| {
        knob(ui, &mut fp.mix, 0.0..=1.0, "mix", 1.0);
        crate::guide_ui::checkbox(ui, &mut fp.mask_invert, "invert mask");
    });
}

const PIP_GLOW_TINT: u8 = 1;
const PIP_FLARE_TINT: u8 = 2;
const PIP_FLARE_HALO: u8 = 3;
const PIP_FLARE_STREAK: u8 = 4;
const PIP_FLARE_VEIL: u8 = 5;
const PIP_PAINT: u8 = 6;
const PIP_RAMP0: u8 = 7;
const PIP_RAMP1: u8 = 8;
/// Tints of the 4 Caustics groups (9 to 12), constant albedo (13).
const PIP_CAUS_TINT0: u8 = 9;
const PIP_CAUS_ALBEDO: u8 = 13;
pub(crate) const PIP_CK_SCREEN: u8 = 14;
pub(crate) const PIP_CK_ABIAS: u8 = 15;
pub(crate) const PIP_CK_DBIAS: u8 = 16;
pub(crate) const PIP_CK_REPLACE: u8 = 17;

pub(crate) fn pipette_get(ctx: &egui::Context) -> u8 {
    ctx.data(|d| d.get_temp::<u8>(egui::Id::new("pipette"))).unwrap_or(0)
}

pub(crate) fn pipette_set(ctx: &egui::Context, v: u8) {
    ctx.data_mut(|d| d.insert_temp(egui::Id::new("pipette"), v));
}

/// Picker button next to a color choice: arms the picker for this field.
pub(crate) fn pipette_button(ui: &mut egui::Ui, field: u8) {
    let on = pipette_get(ui.ctx()) == field;
    let r = crate::icons::button_ex(ui, "pipette", 13.0, t("Eyedropper: Ctrl+click in the image picks the color, hold Ctrl and drag to vary it; Ctrl+Shift+drag: average of an area (Esc or 💧: off)"), true, on);
    if r.clicked() {
        pipette_set(ui.ctx(), if on { 0 } else { field });
    }
}

/// Caustics panel (GearCaustics live settings). `bake`: None = no texture connected,
/// Some(None) = texture without description (.json), Some(Some(..)) = the bake.
fn caustics_panel(
    ui: &mut egui::Ui,
    cp: &mut adam_engine::CausticsParams,
    bake: Option<&Option<adam_engine::CausticsBake>>,
    runner: &caustics_bake::Runner,
) -> Option<CausAction> {
    let d = adam_engine::CausticsParams::default();
    let mut act = None;
    crate::theme::section(ui, t("Scene and bake"), bake.is_none(), |ui| {
        ui.horizontal(|ui| {
            ui.label("USD");
            ui.add(egui::TextEdit::singleline(&mut cp.usd).desired_width(ui.available_width() - 190.0));
            if crate::guide_ui::button(ui, "Open…").on_hover_text(t("choose the USD scene the render was made from")).clicked() {
                if let Some(p) = rfd::FileDialog::new().set_title(t("USD scene")).add_filter("USD", &crate::any_case(&["usd", "usda", "usdc", "usdz"])).pick_file() {
                    cp.usd = p.to_string_lossy().replace('\\', "/");
                }
            }
            if crate::guide_ui::button(ui, "From render").on_hover_text(t("the USD scene the render comes from (husk:usd_file metadata); reconnects its latest bake")).clicked() {
                act = Some(CausAction::FromRender);
            }
        });
        let no_usd = t("needs the USD scene: “From render” or “Open…”");
        if cp.usd.trim().is_empty() {
            ui.add(
                egui::Label::new(
                    egui::RichText::new(t("No USD scene: the bake sends light through the scene's geometry (the P and N passes are not enough). “From render” finds it in the render's metadata, “Open…” chooses it."))
                        .color(crate::theme::warn()),
                )
                .wrap(),
            );
        }
        ui.horizontal(|ui| {
            if crate::guide_ui::button_enabled(ui, !runner.busy() && !cp.usd.is_empty(), "Analyze scene").on_disabled_hover_text(no_usd).clicked() {
                act = Some(CausAction::Scan);
            }
            ui.weak(if cp.lights.is_empty() { t("lights: not analyzed yet").to_string() } else { fill(t("{} light(s)"), &[&cp.lights.len()]) });
        });
        for l in &mut cp.lights {
            ui.add_enabled_ui(l.usable, |ui| {
                let label = if l.usable { format!("{}  ({:.1}°)", l.name, l.angle) } else { format!("{}  ({:.1}°, {})", l.name, l.angle, l.reason) };
                ui.checkbox(&mut l.on, label);
                if l.on {
                    knob(ui, &mut l.gain, 0.0..=4.0, "gain", 1.0);
                }
            });
        }
        crate::theme::section(ui, t("Virtual lights"), false, |ui| {
            for (i, v) in cp.virtual_lights.iter_mut().enumerate() {
                ui.checkbox(&mut v.on, fill(t("virtual light {}"), &[&(i + 1)]));
                if v.on {
                    let dv = adam_engine::caustics::VirtualLight::default();
                    knob(ui, &mut v.azimuth, -180.0..=180.0, t("azimuth"), dv.azimuth);
                    knob(ui, &mut v.elevation, 0.0..=89.0, t("elevation"), dv.elevation);
                    knob(ui, &mut v.distance, 50.0..=3000.0, "distance (cm)", dv.distance);
                    knob(ui, &mut v.size, 0.1..=300.0, t("size (cm)"), dv.size);
                    knob(ui, &mut v.intensity, 0.0..=50.0, t("intensity"), dv.intensity);
                    ui.horizontal(|ui| {
                        ui.weak(t("color"));
                        crate::color_picker::rgb_button(ui, &mut v.color);
                    });
                }
            }
        });
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "map").on_hover_text(t("how the next bake is laid out; the image changes once it is baked"));
            ui.selectable_value(&mut cp.map_mode, 0, t("render space")).on_hover_text(t("how the next bake is laid out; the image changes once it is baked"));
            ui.selectable_value(&mut cp.map_mode, 1, t("floor map")).on_hover_text(t("how the next bake is laid out; the image changes once it is baked"));
        });
        if cp.map_mode == 0 {
            ui.horizontal(|ui| {
                crate::guide_ui::label(ui, "resolution");
                ui.selectable_value(&mut cp.map_res, 0, t("full"));
                ui.selectable_value(&mut cp.map_res, 1, t("half"));
                ui.selectable_value(&mut cp.map_res, 2, t("quarter"));
            });
        }
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "quality");
            ui.selectable_value(&mut cp.quality, 0, t("draft (seconds)"));
            ui.selectable_value(&mut cp.quality, 1, t("final (~1 min)"));
        });
        knob(ui, &mut cp.focus, 0.25..=3.0, "Focus", 1.0);
        crate::theme::section(ui, t("Material roughness"), false, |ui| {
            for (g, label) in CAUS_GROUP_LABELS.iter().enumerate() {
                knob(ui, &mut cp.rough[g], 0.0..=3.0, t(*label), 1.0);
            }
        });
        if let Some(job) = &runner.job {
            ui.add(egui::ProgressBar::new(runner.progress.0).text(format!(
                "{} — {} ({:.0} s)",
                if job.kind == caustics_bake::JobKind::Bake { t("baking") } else { t("analyzing") },
                runner.progress.1,
                job.started.elapsed().as_secs_f64()
            )));
            if crate::guide_ui::button(ui, "Cancel").clicked() {
                act = Some(CausAction::Cancel);
            }
        } else if ui.add_enabled(!cp.usd.is_empty(), egui::Button::new(egui::RichText::new(t("Bake")).strong())).on_disabled_hover_text(no_usd).clicked() {
            act = Some(CausAction::Bake);
        }
    });
    crate::sections::band(ui, "Bake");
    match bake {
        None => {
            ui.colored_label(crate::theme::warn(), t("Not baked yet: “From render”, then “Bake” (or connect the Read of a bake to the texture input)."));
        }
        Some(None) => {
            ui.colored_label(crate::theme::error(), t("Texture without description: the bake's .json must sit next to the EXR."));
        }
        Some(Some(b)) => {
            let mode = if b.camera() { t("camera (render image space)") } else { t("floor map (via the P pass)") };
            let q: &str = if b.quality.is_empty() { "-" } else { &b.quality };
            ui.add(egui::Label::new(egui::RichText::new(fill(t("Bake {} — {}, {}×{}, texel {} cm"), &[&q, &mode, &b.width, &b.height, &format!("{:.2}", b.texel)])).weak()).wrap());
        }
    }
    ui.weak(t("P and albedos: “aovs” input if connected, otherwise the image."));
    // the view only shows a bake: greyed until one is connected
    let baked = matches!(bake, Some(Some(_)));
    ui.add_enabled_ui(baked, |ui| {
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "view");
            ui.selectable_value(&mut cp.view, 0, t("Result"));
            ui.selectable_value(&mut cp.view, 1, t("Caustics only"));
            ui.selectable_value(&mut cp.view, 2, t("Texture")).on_hover_text(t("the baked map itself (with the look), without the floor albedo nor the floor mask"));
        })
        .response
        .on_disabled_hover_text(t("shows a bake: nothing to show until one is connected"));
    });
    crate::theme::section(ui, t("Look (live, no re-bake)"), true, |ui| {
        knob(ui, &mut cp.exposure, -6.0..=6.0, "Exposure", d.exposure);
        for (g, label) in CAUS_GROUP_LABELS.iter().enumerate() {
            knob(ui, &mut cp.gain[g], 0.0..=4.0, t(*label), 1.0);
            ui.horizontal(|ui| {
                ui.weak(t("tint"));
                crate::color_picker::rgb_button_pip(ui, &mut cp.tint[g], PIP_CAUS_TINT0 + g as u8);
            });
        }
        knob(ui, &mut cp.sharpness, -1.0..=1.0, "Sharpness", d.sharpness);
        knob(ui, &mut cp.softness, 0.0..=20.0, "Softness (cm)", d.softness);
        knob(ui, &mut cp.threshold, 0.0..=0.95, "Threshold", d.threshold);
        knob(ui, &mut cp.contrast, 0.2..=4.0, "Contrast", d.contrast);
        knob(ui, &mut cp.dispersion, 0.0..=0.05, "Dispersion", d.dispersion);
        knob(ui, &mut cp.ripple_amount, 0.0..=10.0, "Ripple (cm)", d.ripple_amount);
        knob(ui, &mut cp.ripple_size, 1.0..=300.0, "Ripple size (cm)", d.ripple_size);
        knob(ui, &mut cp.ripple_seed, 0.0..=100.0, "Ripple seed", d.ripple_seed);
        knob(ui, &mut cp.glow_amount, 0.0..=2.0, "Glow", d.glow_amount);
        knob(ui, &mut cp.glow_size, 0.5..=50.0, "Glow size (cm)", d.glow_size);
    });
    crate::theme::section(ui, t("Floor transform"), false, |ui| {
        knob(ui, &mut cp.xf_tx, -200.0..=200.0, "Slide X (cm)", 0.0);
        knob(ui, &mut cp.xf_tz, -200.0..=200.0, "Slide Z (cm)", 0.0);
        knob(ui, &mut cp.xf_rotate, -180.0..=180.0, "Rotate", 0.0);
        knob(ui, &mut cp.xf_scale, 0.25..=4.0, "Scale", 1.0);
    });
    crate::theme::section(ui, t("Floor"), false, |ui| {
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "response");
            ui.selectable_value(&mut cp.albedo_mode, 0, t("diffuse + specular"));
            ui.selectable_value(&mut cp.albedo_mode, 1, t("diffuse"));
            ui.selectable_value(&mut cp.albedo_mode, 2, t("constant"));
        });
        if cp.albedo_mode == 2 {
            ui.horizontal(|ui| {
                crate::guide_ui::label(ui, "albedo");
                crate::color_picker::rgb_button_pip(ui, &mut cp.albedo_color, PIP_CAUS_ALBEDO);
            });
        }
        knob(ui, &mut cp.floor_tol, 0.1..=20.0, "Floor tolerance (cm)", d.floor_tol);
        ui.horizontal(|ui| {
            ui.label("layer P");
            ui.add(egui::TextEdit::singleline(&mut cp.p_layer).desired_width(90.0));
        });
    });
    crate::theme::section(ui, t("Mask & Mix"), true, |ui| {
        knob(ui, &mut cp.mix, 0.0..=1.0, "mix", 1.0);
        crate::guide_ui::checkbox(ui, &mut cp.mask_invert, "invert mask");
    });
    if ui.button("Reset look").clicked() {
        let d = adam_engine::CausticsParams::default();
        cp.exposure = d.exposure;
        cp.gain = d.gain;
        cp.tint = d.tint;
        cp.sharpness = d.sharpness;
        cp.softness = d.softness;
        cp.threshold = d.threshold;
        cp.contrast = d.contrast;
        cp.dispersion = d.dispersion;
        cp.ripple_amount = d.ripple_amount;
        cp.ripple_size = d.ripple_size;
        cp.ripple_seed = d.ripple_seed;
        cp.glow_amount = d.glow_amount;
        cp.glow_size = d.glow_size;
        cp.xf_tx = d.xf_tx;
        cp.xf_tz = d.xf_tz;
        cp.xf_rotate = d.xf_rotate;
        cp.xf_scale = d.xf_scale;
    }
    act
}

/// Linear non-premultiplied rgba color button (with alpha).
/// rgba color: hue (rgb picker) and alpha separate — with alpha at 0, a premultiplied
/// rgba picker lost the chosen hue.
fn edit_rgba(ui: &mut egui::Ui, c: &mut [f32; 4], pip: u8) {
    crate::color_picker::rgba_button_pip(ui, c, pip);
    crate::numfield::add(ui, egui::DragValue::new(&mut c[3]).range(0.0..=1.0).speed(0.01).max_decimals(2).prefix("α "));
}

/// Ramp panel: preview of the gradient and its curve, shape, profile, colors, positions.
/// Preview bar of the linear / radial gradient, editable in place.
fn ramp_bar(ui: &mut egui::Ui, rp: &mut adam_engine::RampParams) {
    use adam_engine::{RampInterp, RampShape};
    // preview: checkerboard (transparency), gradient, profile curve in yellow; editable like
    // a gradient editor: midpoint diamond to drag, color stops under the bar (click:
    // color), right-click: profile
    let w = ui.available_width();
    let (full, resp) = ui.allocate_exact_size(egui::vec2(w, 54.0 + 14.0), egui::Sense::click_and_drag());
    let rect = egui::Rect::from_min_size(full.min, egui::vec2(w, 54.0));
    let stops = egui::Rect::from_min_max(egui::pos2(full.min.x, rect.max.y), full.max);
    // end colors: those of the gradient, or of the first and last point along the path
    let path_ends = rp.shape == RampShape::Path && rp.points.len() >= 2;
    let (c_start, c_end) = if path_ends { (rp.points[0].color, rp.points[rp.points.len() - 1].color) } else { (rp.color0, rp.color1) };
    let mid_id = ui.id().with("ramp_mid_drag");
    let stop_id = ui.id().with("ramp_stop_open");
    let pointer = ui.input(|i| i.pointer.interact_pos());
    let mx0 = rect.min.x + rp.midpoint * rect.width();
    // drag the midpoint
    if resp.drag_started_by(egui::PointerButton::Primary) && pointer.is_some_and(|q| (q.x - mx0).abs() < 10.0 && rect.contains(q)) {
        ui.data_mut(|d| d.insert_temp(mid_id, true));
    }
    let mid_drag = ui.data(|d| d.get_temp::<bool>(mid_id)).unwrap_or(false);
    if mid_drag {
        if let Some(q) = pointer {
            rp.midpoint = ((q.x - rect.min.x) / rect.width()).clamp(0.02, 0.98);
        }
        if !ui.input(|i| i.pointer.primary_down()) {
            ui.data_mut(|d| d.remove::<bool>(mid_id));
        }
    }
    if pointer.is_some_and(|q| (q.x - mx0).abs() < 10.0 && rect.contains(q)) || mid_drag {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    // color stops: click = color of this end
    if resp.clicked() {
        if let Some(q) = pointer.filter(|q| stops.contains(*q)) {
            let k: u8 = if q.x < rect.center().x { 0 } else { 1 };
            let cur = ui.data(|d| d.get_temp::<u8>(stop_id));
            ui.data_mut(|d| if cur == Some(k) { d.remove::<u8>(stop_id); } else { d.insert_temp(stop_id, k); });
        }
    }
    resp.context_menu(|ui| {
        for (it, name) in [(RampInterp::Linear, "linear"), (RampInterp::Smooth, "smooth"), (RampInterp::Smooth0, "smooth start"), (RampInterp::Smooth1, "smooth end")] {
            if ui.selectable_label(rp.interp == it, t(name)).clicked() {
                rp.interp = it;
                ui.close();
            }
        }
    });
    let p = ui.painter_at(full);
    let cell = 9.0;
    let mut y = rect.min.y;
    let mut row = 0;
    while y < rect.max.y {
        let mut x = rect.min.x + if row % 2 == 0 { 0.0 } else { cell };
        while x < rect.max.x {
            p.rect_filled(egui::Rect::from_min_size(egui::pos2(x, y), egui::vec2(cell, cell)).intersect(rect), 0.0, egui::Color32::from_gray(90));
            x += 2.0 * cell;
        }
        y += cell;
        row += 1;
    }
    let n = 96;
    let mut mesh = egui::Mesh::default();
    for k in 0..=n {
        let t = k as f32 / n as f32;
        let v = rp.profile(t);
        let c: Vec<f32> = (0..4).map(|i| c_start[i] + (c_end[i] - c_start[i]) * v).collect();
        let col = egui::Color32::from(egui::Rgba::from_rgba_unmultiplied(c[0], c[1], c[2], c[3].clamp(0.0, 1.0)));
        let x = rect.min.x + t * rect.width();
        mesh.colored_vertex(egui::pos2(x, rect.min.y), col);
        mesh.colored_vertex(egui::pos2(x, rect.max.y), col);
        if k > 0 {
            let b = (2 * k) as u32;
            mesh.add_triangle(b - 2, b - 1, b);
            mesh.add_triangle(b - 1, b + 1, b);
        }
    }
    p.add(egui::Shape::mesh(mesh));
    let curve: Vec<egui::Pos2> = (0..=n)
        .map(|k| {
            let t = k as f32 / n as f32;
            egui::pos2(rect.min.x + t * rect.width(), rect.max.y - 3.0 - rp.profile(t) * (rect.height() - 6.0))
        })
        .collect();
    p.add(egui::Shape::line(curve.clone(), egui::Stroke::new(3.0, egui::Color32::from_black_alpha(160))));
    p.add(egui::Shape::line(curve, egui::Stroke::new(1.5, egui::Color32::from_rgb(255, 200, 60))));
    let mx = rect.min.x + rp.midpoint * rect.width();
    p.line_segment([egui::pos2(mx, rect.min.y), egui::pos2(mx, rect.max.y)], egui::Stroke::new(1.0, egui::Color32::from_rgb(255, 200, 60)));
    // midpoint diamond (draggable)
    let d = 6.0;
    let c = egui::pos2(mx, rect.min.y + d + 1.0);
    p.add(egui::Shape::convex_polygon(
        vec![c + egui::vec2(0.0, -d), c + egui::vec2(d, 0.0), c + egui::vec2(0.0, d), c + egui::vec2(-d, 0.0)],
        egui::Color32::from_rgb(255, 200, 60),
        egui::Stroke::new(1.0, egui::Color32::from_black_alpha(180)),
    ));
    p.rect_stroke(rect, 0.0, egui::Stroke::new(1.0, egui::Color32::from_gray(140)), egui::StrokeKind::Inside);
    // color stops under the bar (start, end)
    let open = ui.data(|d| d.get_temp::<u8>(stop_id));
    for (k, x, col) in [(0u8, rect.min.x + 6.0, c_start), (1u8, rect.max.x - 6.0, c_end)] {
        let top = egui::pos2(x, stops.min.y + 1.0);
        let fill = egui::Color32::from(egui::Rgba::from_rgba_unmultiplied(col[0], col[1], col[2], 1.0));
        p.add(egui::Shape::convex_polygon(
            vec![top, top + egui::vec2(6.0, 11.0), top + egui::vec2(-6.0, 11.0)],
            fill,
            egui::Stroke::new(if open == Some(k) { 2.0 } else { 1.0 }, if open == Some(k) { egui::Color32::from_rgb(255, 200, 60) } else { egui::Color32::from_gray(200) }),
        ));
    }
    if let Some(k) = open {
        ui.horizontal(|ui| {
            ui.label(if k == 0 { t("start colour") } else { t("end colour") });
            if path_ends {
                let last = rp.points.len() - 1;
                edit_rgba(ui, &mut rp.points[if k == 0 { 0 } else { last }].color, crate::color_picker::PIP_ANY);
            } else {
                edit_rgba(ui, if k == 0 { &mut rp.color0 } else { &mut rp.color1 }, crate::color_picker::PIP_ANY);
            }
        });
    }

}

fn ramp_panel(ui: &mut egui::Ui, rp: &mut adam_engine::RampParams, edit: &mut ramp_ui::RampEdit) {
    crate::sections::band(ui, "Ramp");
    use adam_engine::{RampInterp, RampShape};
    if rp.shape != RampShape::Path {
        ramp_bar(ui, rp);
    }
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "shape");
        ui.selectable_value(&mut rp.shape, RampShape::Linear, t("linear"));
        ui.selectable_value(&mut rp.shape, RampShape::Radial, "radial");
        if ui.selectable_label(rp.shape == RampShape::Path, t("free-form")).on_hover_text(t("Colour points placed on the image, each with its own size")).clicked() {
            rp.shape = RampShape::Path;
            ramp_ui::ensure_path(rp);
        }
    });
    if rp.shape == RampShape::Path {
        use adam_engine::FreeMode;
        let lines = rp.free_mode == FreeMode::Lines;
        egui::Grid::new("ramp_free").num_columns(2).spacing([10.0, 4.0]).show(ui, |ui| {
            crate::guide_ui::label(ui, "built from");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut rp.free_mode, FreeMode::Points, t("● points"))
                    .on_hover_text(t("Each point is a patch of colour around itself"));
                ui.selectable_value(&mut rp.free_mode, FreeMode::Lines, t("〰 lines"))
                    .on_hover_text(t("A line runs through the points; the colour follows the line"));
            });
            ui.end_row();
            crate::guide_ui::label(ui, "transitions");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut rp.soft, false, t("sharp")).on_hover_text(t("Each pixel takes the colour of the nearest point"));
                ui.selectable_value(&mut rp.soft, true, t("soft")).on_hover_text(t("All the points blend, the nearest weighing the most"));
            });
            ui.end_row();
            crate::guide_ui::label(ui, "beyond the circles");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut rp.fade, false, t("colour continues")).on_hover_text(t("The colours fill the whole image"));
                ui.selectable_value(&mut rp.fade, true, t("fades out")).on_hover_text(t("Each colour fades out at its circle: the image shows through"));
            });
            ui.end_row();
            if lines {
                crate::guide_ui::label(ui, "between points");
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut rp.interp, RampInterp::Linear, t("linear"));
                    ui.selectable_value(&mut rp.interp, RampInterp::Smooth, t("smooth"));
                });
                ui.end_row();
            }
        });
        ui.separator();
        // points: number (selection), color, size, corner / curve (line), removal
        let mut remove = None;
        let n = rp.points.len();
        let min_n = if lines { 2 } else { 1 };
        for (k, q) in rp.points.iter_mut().enumerate() {
            // the point selected in the viewer is highlighted; clicking its number selects it
            let on = edit.sel == Some(k) || edit.multi.contains(&k);
            let frame = if on { egui::Frame::new().fill(crate::theme::accent().gamma_multiply(0.35)).corner_radius(3.0) } else { egui::Frame::new() };
            frame.show(ui, |ui| ui.horizontal(|ui| {
                let label = if on { format!("▶ {}", k + 1) } else { format!("   {}", k + 1) };
                if ui.selectable_label(on, label).clicked() {
                    edit.sel = Some(k);
                    edit.multi.clear();
                }
                edit_rgba(ui, &mut q.color, crate::color_picker::PIP_ANY);
                crate::guide_ui::label(ui, "size");
                crate::numfield::add(ui, egui::DragValue::new(&mut q.spread).range(1.0..=20000.0).speed(1.0).suffix(" px"))
                    .on_hover_text(t("Radius of the point's circle: the bigger, the more room its colour takes"));
                if lines {
                    ui.selectable_value(&mut q.smooth, false, t("corner"));
                    ui.selectable_value(&mut q.smooth, true, t("curve"));
                }
                if n > min_n && ui.small_button("🗑").clicked() {
                    remove = Some(k);
                }
            }));
        }
        if let Some(k) = remove {
            rp.points.remove(k);
        }
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "all sizes");
            if ui.small_button("−").on_hover_text(t("Every circle 20 % smaller")).clicked() {
                rp.points.iter_mut().for_each(|q| q.spread = (q.spread * 0.8).max(1.0));
            }
            if ui.small_button("+").on_hover_text(t("Every circle 25 % bigger")).clicked() {
                rp.points.iter_mut().for_each(|q| q.spread *= 1.25);
            }
        });
        ui.add_space(4.0);
        ui.weak(if lines {
            t("In the viewer: drag a point to move it · drag the dotted circle of a selected point to resize it · Ctrl+click: add a point · Ctrl+A: all the points · Z: corner ↔ curve · Del: remove the selected point.")
        } else {
            t("In the viewer: drag a point to move it · drag the dotted circle of a selected point to resize it · Ctrl+click: add a point · Ctrl+A: all the points · Del: remove the selected point.")
        });
        return;
    }
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "profile");
        ui.selectable_value(&mut rp.interp, RampInterp::Linear, t("linear"));
        ui.selectable_value(&mut rp.interp, RampInterp::Smooth, t("smooth"));
        ui.selectable_value(&mut rp.interp, RampInterp::Smooth0, t("smooth start"));
        ui.selectable_value(&mut rp.interp, RampInterp::Smooth1, t("smooth end"));
    });
    knob(ui, &mut rp.midpoint, 0.02..=0.98, t("midpoint (50%)"), 0.5);
    ui.horizontal(|ui| {
        // the handle touched in the viewer (0 or 1) is highlighted
        let mut tag = |ui: &mut egui::Ui, k: u8, name: &str| {
            let on = edit.handle == Some(k);
            let txt = if on { egui::RichText::new(format!("▶ {name}")).color(crate::theme::accent()).family(crate::theme::bold_family()) } else { egui::RichText::new(name) };
            if ui.selectable_label(false, txt).clicked() {
                edit.handle = Some(k);
            }
        };
        tag(ui, 0, t("color 0"));
        edit_rgba(ui, &mut rp.color0, PIP_RAMP0);
        tag(ui, 1, t("color 1"));
        edit_rgba(ui, &mut rp.color1, PIP_RAMP1);
        if crate::guide_ui::button(ui, "↔ reverse").clicked() {
            std::mem::swap(&mut rp.color0, &mut rp.color1);
        }
    });
    ui.separator();
    let (len, ang) = {
        let d = [rp.p1[0] - rp.p0[0], rp.p1[1] - rp.p0[1]];
        ((d[0] * d[0] + d[1] * d[1]).sqrt(), (-d[1]).atan2(d[0]).to_degrees())
    };
    ui.label(fill(t("length {} px · angle {}°"), &[&format!("{len:.0}"), &format!("{ang:.1}")]));
    // pixel-exact positions (double-click on the bar: keeps the value)
    let (p0, p1) = (rp.p0, rp.p1);
    knob(ui, &mut rp.p0[0], 0.0..=8000.0, t("start x (0)"), p0[0]);
    knob(ui, &mut rp.p0[1], 0.0..=8000.0, t("start y (0)"), p0[1]);
    knob(ui, &mut rp.p1[0], 0.0..=8000.0, t("end x (1)"), p1[0]);
    knob(ui, &mut rp.p1[1], 0.0..=8000.0, t("end y (1)"), p1[1]);
    ui.weak(t("Mouse over the image: drag the 0 / 1 handles, the diamond (midpoint) or the line (moves\neverything); dragging elsewhere draws a new gradient. Shift: angle in 45° steps.\nMiddle-click: pan."));
}

/// Viewer backgrounds: (name, rgb display value, 1 = solid / 0 = checkerboard).
/// The neutral photo gray is 18 % middle gray (linear) encoded sRGB.
/// English labels of the Flare views (same order as `adam_engine::FLARE_VIEWS`).
const FLARE_VIEW_LABELS: [&str; 4] = ["Result", "Flare only", "Veil only", "Flare + veil"];
/// English labels of the caustics material groups (same order as `adam_engine::caustics::GROUP_LABELS`).
const CAUS_GROUP_LABELS: [&str; 4] = ["Rims", "Glass", "Car paint", "Mirrors"];

/// Write render in progress (still image or sequence range).
struct RenderRun {
    id: usize,
    name: String,
    first: i32,
    cur: i32,
    last: i32,
    /// Frame displayed before the render (restored at the end).
    back: i32,
    seq: bool,
    task: Option<adam_render::RenderTask>,
    writing: bool,
    t0: std::time::Instant,
    path: String,
    last_stats: String,
    /// Video formats: the clip open across the frames (dropped on cancel or failure: no file left).
    sink: adam_render::OutputSink,
    /// The Write's "Skip frames already on disk": frames whose file exists are left, and counted.
    skip_existing: bool,
    skipped: usize,
    /// Start time (Unix seconds) and last time the status file was written.
    started_unix: u64,
    published: Option<std::time::Instant>,
}

fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Progress of the Write render in progress, read by
/// other tools on this PC (LorasMaker's worker shows it in its Machines tab, with the end time).
/// File: LOCALAPPDATA/GearComp/render_status.json.
fn render_status_path() -> Option<std::path::PathBuf> {
    // (the data folder: an isolated session's own under --home)
    std::env::var_os("LOCALAPPDATA").map(|_| adam_core::platform::data_dir().join("render_status.json"))
}

/// Writes the status every 2 s at most (temporary file then rename: readers never see half a
/// file). Readers ignore a file older than a minute, so a crash leaves nothing stale for long.
fn publish_render_status(run: &mut RenderRun, overall: f32, n_frames: i32, elapsed: f32) {
    if run.published.is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(2)) {
        return;
    }
    run.published = Some(std::time::Instant::now());
    let Some(path) = render_status_path() else { return };
    let done = (run.cur - run.first).max(0);
    let eta = if overall > 0.02 { Some((elapsed / overall * (1.0 - overall)).round() as u64) } else { None };
    let per_frame = if done > 0 { Some(elapsed / done as f32) } else { None };
    let st = serde_json::json!({
        "write": run.name, "frame": run.cur, "done": done, "total": n_frames, "progress": overall,
        "output": run.path, "started_unix": run.started_unix, "eta_s": eta, "s_per_frame": per_frame,
        "pid": std::process::id(),
    });
    if let Some(d) = path.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let tmp = path.with_extension("json.tmp");
    if std::fs::write(&tmp, st.to_string()).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

fn clear_render_status() {
    if let Some(path) = render_status_path() {
        let _ = std::fs::remove_file(path);
    }
}

/// Viewer info bar height (screen points).
const INFO_BAR_H: f32 = 29.0;

const VIEWER_BGS: [(&str, [f32; 4]); 6] = [
    ("Checkerboard", [0.0, 0.0, 0.0, 0.0]),
    ("Black", [0.0, 0.0, 0.0, 1.0]),
    ("Dark grey", [0.13, 0.13, 0.13, 1.0]),
    ("Photo neutral grey (18%)", [0.4613, 0.4613, 0.4613, 1.0]),
    ("Light grey", [0.75, 0.75, 0.75, 1.0]),
    ("White", [1.0, 1.0, 1.0, 1.0]),
];

fn prefs_path() -> Option<PathBuf> {
    Some(adam_core::platform::config_dir().join("viewer_bg.txt"))
}

fn load_viewer_bg() -> usize {
    prefs_path()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| s.trim().parse().ok())
        .filter(|&k: &usize| k < VIEWER_BGS.len())
        .unwrap_or(0)
}

fn save_viewer_bg(k: usize) {
    if let Some(p) = prefs_path() {
        let _ = prefs::write_atomic(&p, k.to_string());
    }
}

/// Sequence preloading: 4 threads decode ahead, into the shared RAM cache, the
/// upcoming frames (layers the graph reads; network reading of an EXR is slow, several
/// files at once go faster). Each new plan replaces the previous one.
/// Preload threads' work: frames to decode into RAM (priority), then the rest
/// of the sequence to copy locally and decode while the RAM cache has room.
#[derive(Default)]
struct PrefetchPlan {
    /// Full resolution of the displayed frame (viewer zoomed in, stopped): first.
    full: Vec<(String, Vec<String>)>,
    /// Proxies of the upcoming frames, then of the whole range.
    ram: Vec<(String, Vec<String>)>,
    copy: Vec<(String, Vec<String>)>,
    /// false: the displayed branch reads no sequence → local copy only, no decoding.
    decode: bool,
}

fn spawn_prefetch() -> std::sync::mpsc::Sender<PrefetchPlan> {
    use std::sync::{Arc, Condvar, Mutex};
    let (tx, rx) = std::sync::mpsc::channel::<PrefetchPlan>();
    let shared: Arc<(Mutex<PrefetchPlan>, Condvar)> = Arc::new((Mutex::new(PrefetchPlan::default()), Condvar::new()));
    // dispatcher: the most recent plan replaces the queue
    {
        let shared = shared.clone();
        std::thread::Builder::new()
            .name("adam-prefetch-plan".into())
            .spawn(move || {
                while let Ok(mut p) = rx.recv() {
                    while let Ok(q) = rx.try_recv() {
                        p = q;
                    }
                    let (m, cv) = &*shared;
                    if let Ok(mut q) = m.lock() {
                        *q = p;
                    }
                    cv.notify_all();
                }
            })
            .expect("prefetch thread");
    }
    // sequence decoding: half the cores, low priority
    let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads((n / 2).max(2))
            .thread_name(|i| format!("adam-decode-{i}"))
            .start_handler(|_| low_priority())
            .build()
            .expect("decoding pool"),
    );
    for k in 0..4 {
        let shared = shared.clone();
        let pool = pool.clone();
        std::thread::Builder::new()
            .name(format!("adam-prefetch-{k}"))
            .spawn(move || {
                low_priority();
                let disk = DiskCache::from_env();
                loop {
                    let job = {
                        let (m, cv) = &*shared;
                        let mut q = match m.lock() {
                            Ok(q) => q,
                            Err(_) => return,
                        };
                        while q.full.is_empty() && q.ram.is_empty() && q.copy.is_empty() {
                            q = match cv.wait(q) {
                                Ok(q) => q,
                                Err(_) => return,
                            };
                        }
                        let decode = q.decode;
                        if !q.full.is_empty() {
                            (Ok(q.full.remove(0)), 0, decode)
                        } else if q.ram.is_empty() {
                            (Err(q.copy.remove(0)), 1, decode)
                        } else {
                            (Ok(q.ram.remove(0)), 1, decode)
                        }
                    };
                    let (job, level, decode) = job;
                    let ((path, names), urgent) = match job {
                        Ok(j) => (j, true),
                        Err(j) => (j, false),
                    };
                    if adam_engine::seq::is_ready(&path, level, &names) {
                        continue;
                    }
                    adam_engine::seq::ensure_local(Path::new(&path));
                    if !decode || (!urgent && !adam_engine::seq::ram_room()) {
                        continue;
                    }
                    // beyond the In / Out range: local copy only once the machine runs short of
                    // RAM (decoding it would only push out frames of the range)
                    if !urgent && !adam_engine::seq::ram_is_kept(&path) && ram_tight() {
                        continue;
                    }
                    // PNG / JPEG / TIFF sequences: several frames decoded at once in the pool (a PNG
                    // inflates on a single thread), straight into tiles of the RAM cache; beyond
                    // the pool's size this thread waits its turn (the plan stays in order)
                    if adam_engine::image_io::is_image_path(Path::new(&path)) {
                        if adam_engine::seq::image_claim(Path::new(&path)) {
                            let p = path.clone();
                            if adam_engine::seq::images_in_flight() > pool.current_num_threads() {
                                pool.install(move || adam_engine::seq::prefetch_image(Path::new(&p)));
                            } else {
                                pool.spawn(move || adam_engine::seq::prefetch_image(Path::new(&p)));
                            }
                        }
                        continue;
                    }
                    if let Ok(src) = Source::open_exr(Path::new(&path), disk.clone()) {
                        src.set_seq(true);
                        let idx: Vec<usize> = names.iter().filter_map(|n| src.layer_index(n)).collect();
                        // decoding in the background pool (low priority): the UI and the computation keep control
                        pool.install(|| {
                            if level == 0 {
                                src.load_layers(&idx);
                            } else {
                                src.load_proxies(&idx);
                                src.cache_pyramid(&idx);
                            }
                        });
                    }
                }
            })
            .expect("prefetch thread");
    }
    tx
}

/// Small "Computing…" card at the top of the viewer (drawn over everything).
fn computing_badge(ctx: &egui::Context, vr: egui::Rect) {
    let p = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("adam-computing")));
    let card = egui::Rect::from_center_size(egui::pos2(vr.center().x, vr.top() + 40.0), egui::vec2(220.0, 34.0));
    p.rect_filled(card.expand(1.0), 6.0, egui::Color32::from_black_alpha(120));
    p.rect_filled(card, 6.0, egui::Color32::from_gray(38));
    p.text(card.center(), egui::Align2::CENTER_CENTER, t("Computing…"), egui::FontId::proportional(14.0), egui::Color32::from_gray(230));
}

impl App {
    /// The displayed node changed and its layers are not in place yet (caching to come or in
    /// progress): what else computes it (thumbnails, histogram) waits.
    fn caching_pending(&self) -> bool {
        self.opening.is_some() || self.caching_wait.is_some() || self.cache_viewed != self.graph_ui.viewed
    }

    /// Caching waiting for the capture of the interface: started as soon as it arrives (or
    /// after a few frames without it).
    fn caching_poll(&mut self, ctx: &egui::Context) {
        let Some((todo, waited)) = self.caching_wait.take() else { return };
        let shot = ctx.input(|i| {
            i.events.iter().find_map(|e| match e {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        });
        if shot.is_none() && waited < 10 {
            self.caching_wait = Some((todo, waited + 1));
            ctx.request_repaint();
            return;
        }
        let bg = shot.map(|img| ctx.load_texture("adam-caching-backdrop", (*img).clone(), egui::TextureOptions::LINEAR));
        self.opening = Some(crate::opening::OpenJob::caching(todo, bg));
        ctx.request_repaint();
    }

    /// Displayed node changed to `id`: the cache follows it. Layers of still images it no
    /// longer uses are freed; those it needs and are not decoded yet go to a "Caching" screen
    /// (progress bar). Returns true when that screen starts (nothing computed this frame).
    fn start_caching(&mut self, id: usize, ctx: &egui::Context) -> bool {
        if self.cache_viewed == Some(id) || self.opening.is_some() {
            return false;
        }
        self.cache_viewed = Some(id);
        // the layers the new node does not use are freed only when the RAM is short: freed at
        // every switch, going back to a node decoded them all again (the switch was instant)
        let freed = if ram_tight() { self.engine.release_unviewed() } else { 0 };
        if freed > 0 {
            note!("viewer: {:.1} GB of layers freed (no longer displayed)", freed as f64 / (1u64 << 30) as f64);
        }
        let todo: Vec<usize> = (0..self.engine.sources.len())
            .filter(|&i| {
                let l = self.engine.preload_layers(i);
                !l.is_empty() && !l.iter().all(|&x| self.engine.sources[i].is_loaded(x))
            })
            .collect();
        if todo.is_empty() {
            return false;
        }
        // the interface stays visible behind the small card: captured first (next frame)
        self.caching_wait = Some((self.preload_order(todo), 0));
        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
        ctx.request_repaint();
        true
    }
}

/// RAM Gear Comp may still take (bytes) without coming within twice the margin where `ram_guard`
/// frees layers.
fn ram_headroom() -> Option<u64> {
    oom::ram_mb().map(|[avail, total, commit, _]| avail.min(commit).saturating_sub(2 * oom::margin_mb(total)) << 20)
}

/// The machine's free RAM is within twice the margin where `ram_guard` frees layers.
fn ram_tight() -> bool {
    oom::ram_mb().is_some_and(|[avail, total, commit, _]| avail.min(commit) < 2 * oom::margin_mb(total))
}

/// Current thread at low priority (background work: the UI and the computation come first).
fn low_priority() {
    adam_core::platform::lower_thread_priority();
}

/// GEAR_COMP_SCREENSHOT=<file.png>: capture of the window after GEAR_COMP_SCREENSHOT_AT seconds
/// (12 by default), by Gear Comp itself (works even with a locked session). For tests.
/// GEAR_COMP_SCREENSHOT_EVERY=<seconds>: then again every that many seconds, into <file>_001.png,
/// <file>_002.png… (an agent drives the window meanwhile, e.g. select_nodes then a capture).
fn screenshot_hook(ctx: &egui::Context) {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    static ASKED: AtomicBool = AtomicBool::new(false);
    static TAKEN: AtomicU32 = AtomicU32::new(0);
    let Some(base) = std::env::var_os("GEAR_COMP_SCREENSHOT") else {
        return;
    };
    let at: f64 = std::env::var("GEAR_COMP_SCREENSHOT_AT").ok().and_then(|v| v.parse().ok()).unwrap_or(12.0);
    let every: Option<f64> = std::env::var("GEAR_COMP_SCREENSHOT_EVERY").ok().and_then(|v| v.parse().ok()).filter(|v: &f64| *v > 0.0);
    let now = ctx.input(|i| i.time);
    let due = match every {
        // capture k (from 0) at `at + k × every`, the next one asked once the previous is written
        Some(e) => now > at + e * TAKEN.load(Ordering::SeqCst) as f64 && !ASKED.swap(true, Ordering::SeqCst),
        None => now > at && !ASKED.swap(true, Ordering::SeqCst),
    };
    if due {
        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
    }
    if every.is_some() {
        ctx.request_repaint_after(std::time::Duration::from_millis(250));
    }
    let path = match every {
        Some(_) => {
            let b = std::path::PathBuf::from(&base);
            let stem = b.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
            b.with_file_name(format!("{stem}_{:03}.png", TAKEN.load(Ordering::SeqCst) + 1)).into_os_string()
        }
        None => base,
    };
    let shot = ctx.input(|i| {
        i.raw.events.iter().find_map(|e| match e {
            egui::Event::Screenshot { image, .. } => Some(image.clone()),
            _ => None,
        })
    });
    if let Some(img) = shot {
        let _ = capture::write_png(Path::new(&path), &img, true);
        trace("screenshot written");
        if every.is_some() {
            TAKEN.fetch_add(1, Ordering::SeqCst);
            ASKED.store(false, Ordering::SeqCst);
        }
    }
}

/// Diagnostic tracer: if GEAR_COMP_TRACE gives a file, each step of the frame is logged there
/// (timestamped, written immediately) to see where Gear Comp hangs.
pub(crate) fn trace(stage: &str) {
    use std::io::Write;
    static FILE: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let f = FILE.get_or_init(|| std::env::var_os("GEAR_COMP_TRACE").and_then(|p| std::fs::File::create(p).ok()).map(std::sync::Mutex::new));
    if let Some(m) = f {
        let t = T0.get_or_init(Instant::now).elapsed().as_secs_f64();
        if let Ok(mut fh) = m.lock() {
            let _ = writeln!(fh, "{t:10.3} s  {stage}");
            let _ = fh.flush();
        }
    }
}

/// egui slider that takes the full available width (keeping room for its text).
fn wide_slider(ui: &mut egui::Ui, slider: egui::Slider) -> egui::Response {
    ui.scope(|ui| {
        ui.spacing_mut().slider_width = (ui.available_width() - 150.0).max(60.0);
        ui.add(slider)
    })
    .inner
}

/// Brush size, hardness, opacity and flow.
fn brush_sliders(ui: &mut egui::Ui, brush: &mut Brush) {
    let r = wide_slider(ui, egui::Slider::new(&mut brush.size, 2.0..=3000.0).logarithmic(true).text(t("size (px) [ ]")));
    if slider_double_clicked(ui, &r) {
        brush.size = 120.0;
    }
    knob(ui, &mut brush.hardness, 0.0..=1.0, t("hardness"), 0.6);
    knob(ui, &mut brush.opacity, 0.05..=1.0, t("opacity"), 1.0);
    knob(ui, &mut brush.flow, 0.01..=1.0, t("flow"), 1.0);
}

/// In-house Grade panel: collapsible sections in GearGrading order.
/// Settings of one part of the Grade, shared by the Grade panel and those of the
/// single-section nodes (Exposure, Tone…): same knobs, same ranges, same defaults.
#[derive(Clone, Copy)]
enum GradeKnobs {
    Exposure,
    Tone,
    Contrast,
    WhiteBalance,
    Wheels,
    Hsl,
    Vibrance,
    Mixer,
    ColorBalance,
    HdrBalance,
    Vignette,
    Volumes,
    Rolloff,
    MaskMix,
}

/// How the global HSL and the Color Mixer compute (one setting for both sections).
fn mixer_mode_combo(ui: &mut egui::Ui, gp: &mut adam_engine::GradeParams, salt: &str) {
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "computed").on_hover_text(t(
            "Perceptual: ranges centred on the colour they name, saturation that slows down before the edge of the displayable colours. Classic: the formulas of scenes made before it.",
        ));
        crate::combo::show(ui, egui::ComboBox::from_id_salt(salt).selected_text(t(gp.mixer_mode.name())), |ui| {
            for m in adam_engine::MixerMode::ALL {
                crate::combo::value(ui, &mut gp.mixer_mode, m, t(m.name()));
            }
        });
    });
}

fn grade_knobs(ui: &mut egui::Ui, gp: &mut adam_engine::GradeParams, part: GradeKnobs) {
    let d = adam_engine::GradeParams::default();
    let rgb = ["R", "G", "B"];
    let zones3 = ["Shadows", "Midtones", "Highlights"];
    match part {
        GradeKnobs::Vignette => {
            // amount < 0: brighter edges; roundness < 0: towards a diamond, > 0: a circle
            // whatever the image's ratio; highlights: protects bright areas from darkening
            knob(ui, &mut gp.vig_amount, -1.0..=1.0, "Amount", 0.0);
            knob(ui, &mut gp.vig_midpoint, 0.0..=1.5, "Midpoint", d.vig_midpoint);
            knob(ui, &mut gp.vig_roundness, -1.0..=1.0, "Roundness", 0.0);
            knob(ui, &mut gp.vig_feather, 0.0..=1.0, "Feather", d.vig_feather);
            knob(ui, &mut gp.vig_highlights, 0.0..=1.0, "Highlights", 0.0);
            knob(ui, &mut gp.vig_center[0], 0.0..=1.0, "Center X", 0.5);
            knob(ui, &mut gp.vig_center[1], 0.0..=1.0, "Center Y", 0.5);
        }
        GradeKnobs::Volumes => {
            knob(ui, &mut gp.volumes[0], -1.0..=2.0, &t("small shapes"), 0.0).on_hover_text(t("Relief of the small shapes and of the matter: folds, grain of a surface, details. Below 0: smoother."));
            knob(ui, &mut gp.volumes[1], -1.0..=2.0, &t("large shapes"), 0.0).on_hover_text(t("Relief of the large shapes: what comes forward and what goes back. Below 0: flatter."));
            knob(ui, &mut gp.volumes_protect, 0.0..=1.0, &t("protect bright areas"), d.volumes_protect).on_hover_text(t("Spares the areas already bright: nothing burns."));
            knob(ui, &mut gp.volumes_size[0], 1.0..=100.0, &t("small size"), d.volumes_size[0]).on_hover_text(t("Size that parts small shapes from large ones, in pixels (as the size of a Blur)."));
            knob(ui, &mut gp.volumes_size[1], 10.0..=500.0, &t("large size"), d.volumes_size[1]).on_hover_text(t("Size of the large shapes, in pixels (as the size of a Blur)."));
        }
        GradeKnobs::Rolloff => {
            knob(ui, &mut gp.rolloff, 0.0..=1.0, &t("rolloff"), 0.0).on_hover_text(t("Above the threshold the light climbs slower and slower towards white and never cuts, as on film. Last step, just before the mask and mix."));
            knob(ui, &mut gp.rolloff_start, 0.05..=1.0, &t("threshold"), d.rolloff_start).on_hover_text(t("Light level from which it acts; below it nothing changes."));
            knob(ui, &mut gp.rolloff_firmness, 0.8..=6.0, &t("firmness"), d.rolloff_firmness).on_hover_text(t("Higher: stays close to the image longer, then rounds faster."));
            knob(ui, &mut gp.rolloff_whiten, 0.0..=1.0, &t("whiten"), d.rolloff_whiten).on_hover_text(t("How much the strongest lights go white."));
            knob(ui, &mut gp.rolloff_hue, 0.0..=1.0, &t("keep hue"), d.rolloff_hue).on_hover_text(t("0: each colour is rounded on its own, a strong red goes to orange then white, as on film; 1: the hue stays."));
        }
        GradeKnobs::Exposure => {
            knob(ui, &mut gp.exposure, -5.0..=5.0, "Exposure", 0.0);
            for k in 0..3 {
                knob(ui, &mut gp.exposure_rgb[k], -3.0..=3.0, &format!("Exposure {}", rgb[k]), 0.0);
            }
        }
        GradeKnobs::Tone => {
            knob(ui, &mut gp.whites, -1.0..=1.0, "Whites", 0.0);
            knob(ui, &mut gp.midtone, -1.0..=1.0, "Midtone", 0.0);
            knob(ui, &mut gp.shadows, -1.0..=1.0, "Shadows", 0.0);
            knob(ui, &mut gp.blacks, -1.0..=1.0, "Blacks", 0.0);
        }
        GradeKnobs::Contrast => {
            knob(ui, &mut gp.contrast, -1.0..=1.0, "Contrast", 0.0);
            for k in 0..3 {
                knob(ui, &mut gp.contrast_rgb[k], -1.0..=1.0, &format!("Contrast {}", rgb[k]), 0.0);
            }
            knob(ui, &mut gp.contrast_pivot, 0.0..=1.0, t("Pivot (ACES = 0.18)"), d.contrast_pivot);
        }
        GradeKnobs::WhiteBalance => {
            knob(ui, &mut gp.temperature, 1500.0..=15000.0, "Temperature K", d.temperature);
            knob(ui, &mut gp.tint, -1.0..=1.0, "Tint", 0.0);
        }
        GradeKnobs::Wheels => {
            let zones = ["Shadows", "Midtones", "Highlights", "Global"];
            for (z, name) in zones.iter().enumerate() {
                ui.label(egui::RichText::new(*name).strong());
                knob(ui, &mut gp.wheels[z][0], -180.0..=180.0, "Hue", 0.0);
                knob(ui, &mut gp.wheels[z][1], -1.0..=1.0, "Sat", 0.0);
                knob(ui, &mut gp.wheels[z][2], -1.0..=1.0, "Lum", 0.0);
            }
            knob(ui, &mut gp.wheels_balance, -1.0..=1.0, "Balance", 0.0);
        }
        GradeKnobs::Hsl => {
            mixer_mode_combo(ui, gp, "hsl_mixer_mode");
            knob(ui, &mut gp.hue, -180.0..=180.0, "Hue", 0.0);
            knob(ui, &mut gp.saturation, -1.0..=1.0, "Saturation", 0.0);
            knob(ui, &mut gp.luminosity, -1.0..=1.0, "Luminosity", 0.0);
        }
        GradeKnobs::Vibrance => {
            knob(ui, &mut gp.vibrance, -1.0..=1.0, "Vibrance", 0.0);
        }
        GradeKnobs::Mixer => {
            mixer_mode_combo(ui, gp, "mixer_mixer_mode");
            // each range's name in its own colour (lightened to read on the dark panel)
            const SHOWN: [(u8, u8, u8); 8] =
                [(242, 92, 92), (242, 167, 92), (235, 225, 90), (100, 225, 100), (90, 225, 225), (120, 130, 255), (175, 115, 255), (240, 100, 240)];
            for (k, name) in adam_engine::MIXER_COLORS.iter().enumerate() {
                let (r, g, b) = SHOWN[k];
                ui.label(egui::RichText::new(*name).strong().color(egui::Color32::from_rgb(r, g, b)));
                knob(ui, &mut gp.mixer[k][0], -1.0..=1.0, "Hue", 0.0);
                knob(ui, &mut gp.mixer[k][1], -1.0..=1.0, "Sat", 0.0);
                knob(ui, &mut gp.mixer[k][2], -1.0..=1.0, "Lum", 0.0);
            }
        }
        GradeKnobs::ColorBalance => {
            knob(ui, &mut gp.cb_master, 0.0..=2.0, "Master amount", 1.0);
            for (z, name) in zones3.iter().enumerate() {
                ui.label(egui::RichText::new(*name).strong());
                knob(ui, &mut gp.cb_amount[z], 0.0..=2.0, "amount", 1.0);
                for k in 0..3 {
                    knob(ui, &mut gp.cb[z][k], -1.0..=1.0, rgb[k], 0.0);
                }
            }
        }
        GradeKnobs::HdrBalance => {
            knob(ui, &mut gp.hdrb_master, 0.0..=2.0, "Master amount", 1.0);
            for (z, name) in zones3.iter().enumerate() {
                ui.label(egui::RichText::new(*name).strong());
                knob(ui, &mut gp.hdrb_amount[z], 0.0..=2.0, "amount", 1.0);
                for k in 0..3 {
                    knob(ui, &mut gp.hdrb[z][k], -1.0..=1.0, rgb[k], 0.0);
                }
            }
        }
        GradeKnobs::MaskMix => {
            knob(ui, &mut gp.mix, 0.0..=1.0, "mix", 1.0);
            crate::guide_ui::checkbox(ui, &mut gp.mask_invert, "invert mask");
        }
    }
}

fn grade_panel(ui: &mut egui::Ui, gp: &mut adam_engine::GradeParams) {
    let section = |ui: &mut egui::Ui, title: &str, open: bool, body: &mut dyn FnMut(&mut egui::Ui)| {
        // GEAR_COMP_TEST_SECTION=<title>: that section alone open (test screenshots)
        let open = std::env::var("GEAR_COMP_TEST_SECTION").map(|s| s == title).unwrap_or(open);
        crate::theme::section(ui, title, open, |ui| body(ui));
    };
    use GradeKnobs as K;
    section(ui, "Tone", true, &mut |ui| {
        grade_knobs(ui, gp, K::Exposure);
        ui.add_space(4.0);
        grade_knobs(ui, gp, K::Tone);
    });
    section(ui, "Contrast", true, &mut |ui| grade_knobs(ui, gp, K::Contrast));
    section(ui, "Volumes", false, &mut |ui| grade_knobs(ui, gp, K::Volumes));
    section(ui, "White Balance", true, &mut |ui| grade_knobs(ui, gp, K::WhiteBalance));
    section(ui, "Color Grading", false, &mut |ui| grade_knobs(ui, gp, K::Wheels));
    section(ui, "Color Mixer", false, &mut |ui| {
        grade_knobs(ui, gp, K::Hsl);
        grade_knobs(ui, gp, K::Vibrance);
        grade_knobs(ui, gp, K::Mixer);
    });
    section(ui, "Color Balance", false, &mut |ui| grade_knobs(ui, gp, K::ColorBalance));
    section(ui, "HDR Balance", false, &mut |ui| grade_knobs(ui, gp, K::HdrBalance));
    section(ui, "Highlight Rolloff", false, &mut |ui| grade_knobs(ui, gp, K::Rolloff));
    section(ui, "Mask & Mix", true, &mut |ui| grade_knobs(ui, gp, K::MaskMix));
    ui.add_space(6.0);
}

/// Panel of a single-section node (Exposure, Tone…): the same settings as in the ColorCorrect.
fn color_op_panel(ui: &mut egui::Ui, cp: &mut adam_engine::ColorOpParams) {
    crate::sections::band(ui, "Operation");
    use adam_engine::ColorOp as O;
    use GradeKnobs as K;
    let gp = &mut cp.grade;
    let parts: &[K] = match cp.op {
        O::Exposure => &[K::Exposure],
        O::Tone => &[K::Tone],
        O::Contrast => &[K::Contrast],
        O::WhiteBalance => &[K::WhiteBalance],
        O::ColorMixer => &[K::Hsl, K::Mixer],
        O::Vibrance => &[K::Vibrance],
        O::ColorGrading => &[K::Wheels],
        O::ColorBalance => &[K::ColorBalance],
        O::HdrBalance => &[K::HdrBalance],
        O::Vignette => &[K::Vignette],
    };
    for &part in parts {
        grade_knobs(ui, gp, part);
    }
    crate::sections::band(ui, "Mix");
    grade_knobs(ui, gp, K::MaskMix);
    ui.add_space(6.0);
    ui.weak(t("Same computation as this section of the ColorCorrect."));
}

/// egui's Slider only catches dragging: the double-click is read directly under the mouse.
fn slider_double_clicked(ui: &egui::Ui, r: &egui::Response) -> bool {
    ui.input(|i| i.pointer.button_double_clicked(egui::PointerButton::Primary) && i.pointer.interact_pos().is_some_and(|p| r.rect.contains(p)))
}

/// A plain slider: double-click puts `v` back to `default` (every setting does). The response,
/// marked changed when it did.
pub(crate) fn slider_reset<T: Copy + PartialEq>(mut r: egui::Response, ui: &egui::Ui, v: &mut T, default: T) -> egui::Response {
    if slider_double_clicked(ui, &r) && *v != default {
        *v = default;
        r.mark_changed();
    }
    r
}

/// Knob: label, value field, bar.
/// Field: the digit right after the text cursor is adjusted with the ↑ / ↓ arrows or the wheel
/// (the step depends on the cursor position: before the units = ±1, before the tenths = ±0.1…);
/// with no cursor in the field, the wheel acts on the digit under the mouse.
/// Alt+drag or middle-click drag on the field: virtual slider, its step from the bar's range
/// (`drag_step`; Shift, Ctrl: finer).
/// Bar: click / drag; double-click = default value. Outside the bar, the value is not
/// clamped, except for 0..1 settings.
pub(crate) fn knob(ui: &mut egui::Ui, v: &mut f32, range: std::ops::RangeInclusive<f32>, label: &str, default: f32) -> egui::Response {
    knob_ex(ui, v, range, label, default, None)
}

/// The frame queued work on the card: computed in bands (`eval_fit`), or any job or upload.
/// A count is no measure of the card's time: a Bokeh of a few dozen jobs can hold it more than a
/// second, so any frame that computed something waits for it. Read before `end_frame`.
fn heavy_frame(engine: &Engine) -> bool {
    let st = engine.stats;
    engine.last_fit.is_some() || st.jobs > 0 || st.uploads > 0
}

/// Waits for the card after a heavy frame, before egui asks for the window's next image. Under
/// Windows with Vulkan, wgpu 30 gives that request one second (FRAME_TIMEOUT_MS) and takes a
/// longer wait for a lost device, while the card is fine (no driver reset, no TDR). The window
/// would have waited for that work anyway.
fn settle_card(engine: &Engine) {
    let t = std::time::Instant::now();
    if let Err(e) = engine.finish_work() {
        trace(&format!("viewer: waiting for the card: {e}"));
    }
    trace(&format!("viewer: card free in {:.0} ms", t.elapsed().as_secs_f64() * 1000.0));
}

/// The virtual slider's step (every 8 px of drag) for a bar spanning `span`: about a hundredth
/// of it, rounded to 1, 2 or 5 times a power of ten (the whole bar in about 800 px); at least 1
/// for an integer setting.
fn drag_step(span: f32, integer: bool) -> f32 {
    let raw = (span.abs() / 100.0).max(1e-6);
    let p = 10f32.powf(raw.log10().floor());
    let s = [1.0, 2.0, 5.0, 10.0].into_iter().map(|m| m * p).find(|s| *s >= raw * 0.999).unwrap_or(10.0 * p);
    if integer { s.max(1.0).round() } else { s }
}

/// Knob with a fixed number of decimals (e.g. scene distances over a large range).
fn knob_dec(ui: &mut egui::Ui, v: &mut f32, range: std::ops::RangeInclusive<f32>, label: &str, default: f32, decimals: usize) -> egui::Response {
    knob_ex(ui, v, range, label, default, Some(decimals))
}

/// Integer knob (number of blades, slices…): no decimals, rounded values.
pub(crate) fn knob_int(ui: &mut egui::Ui, v: &mut f32, range: std::ops::RangeInclusive<f32>, label: &str, default: f32) -> egui::Response {
    let r = knob_ex(ui, v, range, label, default, Some(0));
    *v = v.round();
    r
}

/// Assistant tool list_scenes: current scene, recent ones, the scene files of a folder (newest first).
fn list_scenes(a: &serde_json::Value, current: Option<&Path>, recent: &[String]) -> serde_json::Value {
    let folder = a.get("folder").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()).map(PathBuf::from).or_else(|| current.and_then(|p| p.parent()).map(Path::to_path_buf));
    let mut scenes: Vec<(std::time::SystemTime, String)> = folder
        .as_ref()
        .and_then(|d| std::fs::read_dir(d).ok())
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| adam_core::scene::is_scene(&e.path()))
        .map(|e| (e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), e.file_name().to_string_lossy().to_string()))
        .collect();
    scenes.sort_by(|a, b| b.0.cmp(&a.0));
    scenes.truncate(200);
    serde_json::json!({
        "current": current,
        "recent": recent.iter().take(20).collect::<Vec<_>>(),
        "folder": folder,
        "scenes": scenes.into_iter().map(|(_, n)| n).collect::<Vec<_>>(),
    })
}

/// Assistant tool viewer_settings: applies the viewer settings given (exposure, review tools,
/// guide, aspect mask), returns them all.
#[allow(clippy::too_many_arguments)]
fn viewer_settings(a: &serde_json::Value, rv: &mut review::Review, cmp: &mut compare::Compare, exposure: &mut f32, prefs: &mut prefs::Prefs, engine: &mut Engine, selected: Option<usize>, v3: (&mut Option<geo3d_ui::View3d>, &mut geo3d_ui::View3d), v2d: &mut viewer2d::ViewerTools) -> Result<serde_json::Value, String> {
    use serde_json::Value;
    // the 3D view first: a wrong value there changes nothing else
    let view_3d = match a.get("view_3d") {
        Some(x) if x.is_object() => view3d_tools::apply_json(x, v3.0, v3.1, &engine.graph)?,
        Some(_) => return Err("view_3d: an object (on, view, through, lock, handles…)".into()),
        None => view3d_tools::state_json(v3.0.is_some(), v3.0.as_ref().unwrap_or(&*v3.1)),
    };
    if let Some(e) = a.get("exposure").and_then(Value::as_f64) {
        *exposure = (e as f32).clamp(-20.0, 20.0);
    }
    rv.apply_json(a)?;
    cmp.apply_json(a, engine, selected)?;
    // matte overlay, input process, pixel aspect, overlays, skip (viewer2d.rs)
    if App::viewer2d_apply_json(v2d, prefs, &mut engine.graph, a)? {
        prefs.save();
    }
    let before = (prefs.view_guide, prefs.view_mask, prefs.view_mask_dark);
    if let Some(s) = a.get("guide").and_then(Value::as_str) {
        let k = geo_ui::GUIDE_CHOICES.iter().position(|n| n.eq_ignore_ascii_case(s.trim())).ok_or_else(|| format!("unknown guide “{s}” ({})", geo_ui::GUIDE_CHOICES.join(", ")))?;
        prefs.view_guide = k as u32;
    }
    if let Some(s) = a.get("mask").and_then(Value::as_str) {
        let s = s.trim();
        let k = if s == "none" { Some(0) } else { geo_ui::MASK_CHOICES.iter().position(|m| m.0 == s || m.0.trim_end_matches(":1") == s) };
        prefs.view_mask = k.ok_or_else(|| format!("unknown mask “{s}” (none, 2.39:1, 1.85:1, 16:9, 4:3)"))? as u32;
    }
    if let Some(d) = a.get("mask_darkness").and_then(Value::as_f64) {
        prefs.view_mask_dark = (d as f32).clamp(0.0, 1.0);
    }
    if before != (prefs.view_guide, prefs.view_mask, prefs.view_mask_dark) {
        prefs.save();
    }
    let mut out = rv.to_json();
    if let (Some(o), serde_json::Value::Object(c)) = (out.as_object_mut(), cmp.to_json(&engine.graph)) {
        o.extend(c);
    }
    out["exposure"] = serde_json::json!(*exposure);
    out["guide"] = serde_json::json!(geo_ui::GUIDE_CHOICES.get(prefs.view_guide as usize).copied().unwrap_or("no guide"));
    out["mask"] = serde_json::json!(match prefs.view_mask {
        0 => "none",
        k => geo_ui::MASK_CHOICES.get(k as usize).map_or("none", |m| m.0),
    });
    out["mask_darkness"] = serde_json::json!(prefs.view_mask_dark);
    out["view_3d"] = view_3d;
    if let (Some(o), serde_json::Value::Object(v)) = (out.as_object_mut(), App::viewer2d_json(v2d, prefs, &engine.graph)) {
        o.extend(v);
    }
    Ok(out)
}

/// Assistant tool open_scene: the file to open (full path, or a name next to the current scene).
fn scene_to_open(a: &serde_json::Value, current: Option<&Path>) -> Result<PathBuf, String> {
    let s = a.get("path").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()).ok_or("missing argument “path”")?;
    let mut p = PathBuf::from(s);
    if p.is_relative() {
        if let Some(dir) = current.and_then(|c| c.parent()) {
            p = dir.join(p);
        }
    }
    if p.extension().is_none() {
        let found = adam_core::scene::siblings(&p).next();
        p = found.unwrap_or_else(|| adam_core::scene::with_default_extension(p));
    }
    if !adam_core::scene::is_scene(&p) && !p.extension().is_some_and(|x| x.eq_ignore_ascii_case("ron")) {
        return Err("not a Gear Comp scene (.gcomp)".into());
    }
    if !p.is_file() {
        return Err(format!("no scene at {}", p.display()));
    }
    Ok(p)
}

/// egui memory key: (setting the assistant's guide points at, scroll to it).
const GUIDE_PARAM: &str = "adam_guide_param";

/// Width of the key buttons at the end of each knob (◂ ● ▸).
const KEY_BTN_W: f32 = 24.0;
/// The Properties panel's right edge for this frame (its knobs line up on it).
const PANEL_RIGHT: &str = "panel_right";

/// The key button's dot: hollow and dim when not animated (brighter under the mouse), green
/// outline when animated, filled green on a key, blue when an expression drives it.
/// An animated setting's value field (Gear): background, border, text, dark or light theme.
fn anim_field_colors() -> (egui::Color32, egui::Color32, egui::Color32) {
    if crate::gear_theme::look().dark {
        (egui::Color32::from_rgb(0x2f, 0x5d, 0x36), egui::Color32::from_rgb(0x5f, 0xbf, 0x6a), egui::Color32::from_rgb(0xea, 0xf6, 0xec))
    } else {
        (egui::Color32::from_rgb(0xd9, 0xee, 0xdc), egui::Color32::from_rgb(0x3f, 0x8a, 0x4a), egui::Color32::from_rgb(0x12, 0x30, 0x1a))
    }
}

/// The key button (Gear, 14 px): a `line_control` ring when the setting is not animated, a green
/// ring when it is, a full green disc on a key at the current frame.
fn key_dot(ui: &egui::Ui, r: &egui::Response, animated: bool, keyed: bool, expr: bool) {
    let c = r.rect.center();
    let pal = crate::gear_theme::look().pal;
    let green = anim_field_colors().1;
    let rad = 6.3;
    let (fill, stroke) = if expr {
        (egui::Color32::TRANSPARENT, egui::Color32::from_rgb(130, 160, 240))
    } else if keyed {
        (green, green)
    } else if animated {
        (egui::Color32::TRANSPARENT, green)
    } else if r.hovered() {
        (egui::Color32::TRANSPARENT, pal.ink_muted)
    } else {
        (egui::Color32::TRANSPARENT, pal.line_control)
    };
    ui.painter().circle(c, rad, fill, egui::Stroke::new(1.4, stroke));
}

/// A small triangle pointing left or right, centred in `r`.
fn key_arrow(ui: &egui::Ui, r: egui::Rect, left: bool, col: egui::Color32) {
    let c = r.center();
    let (w, h) = (2.5, 3.5);
    let pts = if left {
        vec![c + egui::vec2(-w, 0.0), c + egui::vec2(w, -h), c + egui::vec2(w, h)]
    } else {
        vec![c + egui::vec2(w, 0.0), c + egui::vec2(-w, h), c + egui::vec2(-w, -h)]
    };
    ui.painter().add(egui::Shape::convex_polygon(pts, col, egui::Stroke::NONE));
}

fn knob_ex(ui: &mut egui::Ui, v: &mut f32, range: std::ops::RangeInclusive<f32>, label: &str, default: f32, dec: Option<usize>) -> egui::Response {
    use egui::text::{CCursor, CCursorRange};
    let (lo, hi) = (*range.start(), *range.end());
    let span = hi - lo;
    let decimals = dec.unwrap_or(if span >= 1000.0 {
        0
    } else if span >= 100.0 {
        1
    } else {
        3
    });
    let int = dec == Some(0);
    let unit = lo >= 0.0 && hi <= 1.0;
    let fix = |x: f32| {
        let x = if int { x.round() } else { x };
        if unit || int { x.clamp(lo, hi) } else { x }
    };
    let fmt = |x: f32| format!("{x:.decimals$}");
    // animation: setting path, animated?, key at this frame?
    let anim = crate::anim_ui::knob(label, v);
    // expression (knob_expr.rs): the field shows the value it gives, the knob does not change it
    let expr = anim.as_ref().and_then(|(p, _, _)| crate::anim_ui::expr_state(p));
    let mut lab_click: Option<egui::Response> = None;
    let mut key_btn: Option<egui::Response> = None;
    let v0 = *v;
    let mut lab_rect = egui::Rect::NOTHING;
    let row = ui.horizontal(|ui| {
        // label, rail, field: half the density gap apart (8 px airy), whatever the row around uses
        ui.spacing_mut().item_spacing.x = crate::gear_theme::look().gap * 0.5;
        // what shows of the panel (it can be wider than the part on screen)
        // the panel's right edge taken once before its rows (props_tab): a row a few px too wide
        // would otherwise widen the next one, and so on down the panel
        let right = ui.data(|d| d.get_temp::<f32>(egui::Id::new(PANEL_RIGHT))).unwrap_or(f32::INFINITY);
        let full = ui.available_width().min(ui.clip_rect().right() - ui.cursor().left()).min(right - ui.cursor().left()) + 1.0;
        // like GearFilm: right-aligned label, bar filled up to the value, field
        // (Gear: a narrow column of labels, the rail takes the rest)
        // (the block's column of labels, the same in every section; a narrow panel shrinks it)
        // (a third of the row up to the shared column: at a fifth, a panel under 300 px cut
        // "translate x" and "translate y" to the same "translate…", and the column jumped
        // from 62 to 104 px when the panel reached 300)
        let lw = (full * 0.34).clamp(60.0, crate::sections::LABEL_W - ui.spacing().item_spacing.x);
        // bold label when the value is no longer the default
        let changed = (*v - default).abs() > 1e-6 * default.abs().max(1.0);
        // the label is the setting's name (its animation key): shown in the interface language
        let shown = crate::i18n::t_dyn(label);
        // Gear: a changed setting in bold `ink`, the others in `ink_muted`
        let text = if changed { egui::RichText::new(shown).family(crate::theme::bold_family()).color(crate::gear_theme::look().pal.ink) } else { egui::RichText::new(shown).color(crate::gear_theme::look().pal.ink_muted) };
        // (the mock-ups' labels: 1 px under the body text, "whitepoint" 60 px wide)
        let text = text.size(crate::gear_theme::look().text_size - 1.0);
        let lab = ui
            .allocate_ui_with_layout(egui::vec2(lw, 18.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.set_min_width(lw);
                ui.add(egui::Label::new(text).truncate())
            })
            .inner;
        lab_rect = lab.rect;
        // a channel's row (r, g, b, a of a split setting: its caller gives the channel's colour
        // as the selection's): a dot of that colour just before the rail, a ring for alpha
        let chan = ui.visuals().selection.bg_fill;
        let mut dot_w = 0.0;
        if let Some(k) = crate::color_picker::CHANNEL_COLORS.iter().position(|c| *c == chan) {
            let (dot, _) = ui.allocate_exact_size(egui::vec2(8.0, 18.0), egui::Sense::hover());
            dot_w = 8.0 + ui.spacing().item_spacing.x;
            if k == 3 {
                ui.painter().circle_stroke(dot.center(), 3.0, egui::Stroke::new(1.2, chan));
            } else {
                ui.painter().circle_filled(dot.center(), 3.5, chan);
            }
        }
        // double-click on the label: default value too
        if slider_double_clicked(ui, &lab) {
            *v = default;
        }
        // Alt + click on the label: key; Ctrl + Shift + click: remove animation
        if let Some((path, animated, _)) = &anim {
            // (dragged onto another setting: copies it, knob_gestures.rs)
            let lc = ui.interact(lab.rect, ui.make_persistent_id(("knob_lab", label, ui.next_auto_id())), egui::Sense::click_and_drag());
            crate::knob_gestures::drag_source(ui, &lc, path, label);
            let m = ui.input(|i| i.modifiers);
            if lc.clicked() && m.alt && !m.shift {
                crate::anim_ui::push(crate::anim_ui::Action::Toggle(path.clone()));
            }
            if lc.clicked() && (m.command || m.ctrl) && m.shift && *animated {
                crate::anim_ui::push(crate::anim_ui::Action::Delete(path.clone()));
            }
            lab_click = Some(lc);
        }
        let mut sv = *v;
        // the field: 62 wide plus its margins, then the key button
        // label, rail, field and key button fill the row (Gear: the key button 1 px after the field)
        ui.spacing_mut().slider_width = (full - lw - dot_w - 60.0 - KEY_BTN_W - 2.0 * ui.spacing().item_spacing.x - 1.0).max(40.0);
        // Gear slider: a 4 px rail in `line`, filled from 0 to the value (from the rail's start
        // when the range does not hold 0) in the accent, only once the setting is changed, a 12 px `ink` handle ringed with the group's ground (both
        // drawn over egui's own, whose fill would always start at the left end)
        let pal = crate::gear_theme::look().pal;
        let bar = ui
            .scope(|ui| {
                ui.spacing_mut().slider_rail_height = 4.0;
                let vis = ui.visuals_mut();
                vis.selection.bg_fill = pal.line;
                vis.widgets.inactive.bg_fill = pal.line;
                vis.widgets.inactive.corner_radius = egui::CornerRadius::same(2);
                for w in [&mut vis.widgets.inactive, &mut vis.widgets.hovered, &mut vis.widgets.active] {
                    w.expansion = 0.0;
                    w.fg_stroke = egui::Stroke::NONE;
                }
                ui.add(egui::Slider::new(&mut sv, range.clone()).show_value(false).clamping(egui::SliderClamping::Never).step_by(if int { 1.0 } else { 0.0 }))
            })
            .inner;
        {
            let r = bar.rect;
            let rad = r.height() / 2.5;
            let k = ((sv - lo) / (hi - lo).max(f32::EPSILON)).clamp(0.0, 1.0);
            let c = egui::pos2(r.left() + rad + k * (r.width() - 2.0 * rad), r.center().y);
            // the fill: from 0 (or the rail's start) to the handle, on either side
            let k0 = ((0.0f32.clamp(lo.min(hi), lo.max(hi)) - lo) / (hi - lo).max(f32::EPSILON)).clamp(0.0, 1.0);
            let x0 = r.left() + rad + k0 * (r.width() - 2.0 * rad);
            let x0 = if k0 <= 0.0 { r.left() } else { x0 };
            let (a, b) = if x0 <= c.x { (x0, c.x) } else { (c.x, x0) };
            // only a changed setting is filled: the others show the bare rail
            if changed && b - a > 0.5 {
                let fill = egui::Rect::from_min_max(egui::pos2(a, r.center().y - 2.0), egui::pos2(b, r.center().y + 2.0));
                ui.painter().rect_filled(fill, egui::CornerRadius::same(2), pal.accent);
            }
            let ink = if bar.hovered() || bar.dragged() { pal.ink } else { pal.ink.gamma_multiply(0.92) };
            ui.painter().circle(c, 6.0, ink, egui::Stroke::new(2.0, pal.sunken));
        }
        // Alt + drag = virtual slider (below): the bar must not jump on click
        let alt_now = ui.input(|i| i.modifiers.alt);
        if bar.changed() && !alt_now {
            *v = fix(sv);
        }
        // a slow frame (render after the change) can bring the button release and the moves
        // that follow together: the slider then takes the pointer's last place, away from where
        // the button was released. The value is that of the release point.
        let release = ui.input(|i| {
            i.events.iter().find_map(|e| match e {
                egui::Event::PointerButton { button: egui::PointerButton::Primary, pressed: false, pos, .. } => Some(*pos),
                _ => None,
            })
        });
        if let Some(rp) = release.filter(|_| (bar.drag_stopped() || bar.dragged()) && !alt_now) {
            // same mapping as egui's slider: the rail without the handle's radius at each end
            let rail = bar.rect.x_range().shrink(bar.rect.height() / 2.5);
            let k = ((rp.x - rail.min) / rail.span().max(1.0)).clamp(0.0, 1.0);
            *v = fix(lo + k * (hi - lo));
        }
        if slider_double_clicked(ui, &bar) {
            *v = default;
        }
        let te_id = ui.make_persistent_id(("knob", label, ui.next_auto_id()));
        let buf_id = te_id.with("buf");
        let focused = ui.memory(|m| m.has_focus(te_id));
        let mut buf: String = if focused { ui.data(|d| d.get_temp::<String>(buf_id)).unwrap_or_else(|| fmt(*v)) } else { fmt(*v) };
        // arrows: intercepted before the field takes them to move the cursor (Shift ×10, Alt ×0.1)
        let arrows = if focused { crate::knob_gestures::handle_knob_field_keys(ui) } else { None };
        // the value: a mono field, `sunken`, 1 px `line_control` border, 4 px corners
        let mut te = egui::TextEdit::singleline(&mut buf).id(te_id).desired_width(60.0).horizontal_align(egui::Align::RIGHT).font(egui::TextStyle::Monospace);
        let mut border = pal.line_control;
        // green field: animated (Gear values, dark / light); blue: driven by an
        // expression (red when it fails)
        if let Some((_, err)) = &expr {
            te = te.background_color(if err.is_some() { crate::anim_ui::EXPR_ERROR_COLOR } else { crate::anim_ui::EXPR_COLOR });
        } else if let Some((_, true, _)) = &anim {
            let (bg, edge, ink) = anim_field_colors();
            te = te.background_color(bg).text_color(ink);
            border = edge;
        }
        let out = ui
            .scope(|ui| {
                let vis = ui.visuals_mut();
                for w in [&mut vis.widgets.inactive, &mut vis.widgets.hovered, &mut vis.widgets.active] {
                    w.corner_radius = egui::CornerRadius::same(4);
                    w.bg_stroke = egui::Stroke::new(1.0, border);
                }
                vis.selection.stroke = egui::Stroke::new(1.0, pal.accent);
                te.show(ui)
            })
            .inner;
        let field = out.response.response.clone();
        // key buttons (◂ ● ▸): always their room, so every knob of a panel lines up; drawn once
        // the setting is known
        ui.spacing_mut().item_spacing.x = 1.0;
        key_btn = Some(ui.allocate_exact_size(egui::vec2(KEY_BTN_W, 18.0), egui::Sense::hover()).1);
        // step of the digit at position `c` of the text (the digit right after c)
        let step_at = |text: &str, c: usize| -> Option<i32> {
            let chars: Vec<char> = text.chars().collect();
            if chars.is_empty() {
                return None;
            }
            let dp = chars.iter().position(|&ch| ch == '.').unwrap_or(chars.len());
            let mut d = c.min(chars.len() - 1);
            while d < chars.len() && !chars[d].is_ascii_digit() {
                d += 1;
            }
            if d >= chars.len() {
                d = (0..chars.len()).rev().find(|&k| chars[k].is_ascii_digit())?;
            }
            Some(if d < dp { (dp - d - 1) as i32 } else { -((d - dp) as i32) })
        };
        let pos_of = |text: &str, e: i32| -> usize {
            let chars: Vec<char> = text.chars().collect();
            let dp = chars.iter().position(|&ch| ch == '.').unwrap_or(chars.len());
            let i = if e >= 0 { dp as i32 - e - 1 } else { dp as i32 - e };
            let first = chars.iter().position(|ch| ch.is_ascii_digit()).unwrap_or(0) as i32;
            i.clamp(first, chars.len() as i32) as usize
        };
        let mut new_val: Option<f32> = None;
        let mut caret_exp: Option<i32> = None;
        // ↑ / ↓: digit after the cursor (an integer setting moves by 1 at least)
        if let Some(units) = arrows {
            if let Some(c) = out.cursor_range.map(|r| usize::from(r.primary.index)) {
                if let Some(e) = step_at(&buf, c) {
                    let st = 10f32.powi(e) * units;
                    let st = if int && st.abs() < 1.0 { st.signum() } else { st };
                    new_val = Some(fix(*v + st));
                    caret_exp = Some(e);
                }
            }
        }
        // step chosen with the keyboard: none = the unit, Shift = the tenth, Ctrl = the hundredth
        let mods = ui.input(|i| i.modifiers);
        let step = if mods.command || mods.ctrl {
            0.01
        } else if mods.shift {
            0.1
        } else {
            1.0
        };
        let row_rect = lab.rect.union(bar.rect).union(field.rect);
        let over = ui.input(|i| i.pointer.hover_pos()).is_some_and(|p| row_rect.contains(p));
        // wheel: only on the numeric field (elsewhere it scrolls the panel);
        // digit after the cursor when editing, otherwise one step of unit / tenth / hundredth
        let wheel_id = te_id.with("wheel");
        if field.hovered() {
            // egui's smooth scrolling spreads over several frames after the notch:
            // while the mouse is over the field, the panel must not scroll at all
            ui.input_mut(|i| i.smooth_scroll_delta = egui::Vec2::ZERO);
            // one wheel notch = one step (raw events; with Shift, the notch may arrive as
            // horizontal scrolling, hence x + y). A slow frame (render after the change) brings
            // moves and notches together: only the notches made while the pointer was really
            // over the field count, so a quick move to the viewer to zoom leaves the value alone.
            // Fractions of a notch (high-resolution or smooth-scrolling wheels) add up until a
            // whole notch, instead of one step per event.
            let (notches, _) = ui.input(|i| {
                let start = i.pointer.latest_pos().map(|p| p - i.pointer.delta());
                i.events.iter().fold((0.0f32, start), |(n, pos), e| match e {
                    egui::Event::PointerMoved(p) => (n, Some(*p)),
                    egui::Event::MouseWheel { unit, delta, .. } if pos.is_some_and(|p| field.rect.contains(p)) => {
                        let d = delta.x + delta.y;
                        let d = match unit {
                            egui::MouseWheelUnit::Line => d,
                            egui::MouseWheelUnit::Point => d / 40.0,
                            egui::MouseWheelUnit::Page => d.signum(),
                        };
                        (n + d, pos)
                    }
                    _ => (n, pos),
                })
            });
            let acc = ui.data(|d| d.get_temp::<f32>(wheel_id)).unwrap_or(0.0) + notches;
            let n = acc.trunc();
            ui.data_mut(|d| d.insert_temp(wheel_id, acc - n));
            if n != 0.0 {
                if focused {
                    if let Some(e) = out.cursor_range.map(|r| usize::from(r.primary.index)).and_then(|c| step_at(&buf, c)) {
                        new_val = Some(fix(*v + 10f32.powi(e) * n));
                        caret_exp = Some(e);
                    }
                } else {
                    new_val = Some(fix(((*v / step).round() + n) * step));
                }
            }
        } else {
            ui.data_mut(|d| d.remove::<f32>(wheel_id));
        }
        // virtual slider: middle-click drag, or Alt+drag, anywhere on the knob; one step every
        // 8 pixels, the step from the bar's range (a 0..1 setting moved by 1 every 8 px went
        // from end to end at once). Shift: ten times coarser, Alt: ten times finer (Alt+drag is
        // the fine one), Ctrl held: up / down changes the step by powers of ten (knob_gestures.rs).
        // The cursor does not move: hidden and brought back to its start point, the value
        // follows the raw mouse motion (no stop at the screen edge). Remote desktop and pen
        // tablets give the raw motion as absolute positions (huge jumps): then the pointer's own
        // motion is used
        let vd_id = te_id.with("vdrag");
        let (press_mid, press_pri, down_mid, down_pri, raw, ptr) = ui.input(|i| {
            (
                i.pointer.button_pressed(egui::PointerButton::Middle),
                i.pointer.button_pressed(egui::PointerButton::Primary),
                i.pointer.button_down(egui::PointerButton::Middle),
                i.pointer.button_down(egui::PointerButton::Primary),
                i.pointer.motion(),
                i.pointer.latest_pos(),
            )
        });
        let mut vd: Option<crate::knob_gestures::VSlide> = ui.data(|d| d.get_temp(vd_id));
        // (Alt + click on the label: animation key, no virtual slider)
        let on_label = ptr.is_some_and(|p| lab.rect.contains(p)) && anim.is_some();
        if vd.is_none() && over && (press_mid || (press_pri && mods.alt && !on_label)) {
            vd = Some(crate::knob_gestures::VSlide::new(ptr.unwrap_or_default()));
        }
        if let Some(mut s) = vd {
            if down_mid || (down_pri && mods.alt) {
                let p = ptr.unwrap_or(s.last);
                // no real mouse moves this far in one frame
                let d = raw.filter(|m| m.x.abs() < 200.0 && m.y.abs() < 200.0).unwrap_or(p - s.last);
                // a whole-number setting moves by 1 at least: a tenth (Alt) rounded back to the
                // same number would never move it
                let base = drag_step(span, int);
                let dv = s.advance(d, base, mods, int);
                if dv != 0.0 {
                    new_val = Some(fix(*v + dv));
                }
                crate::knob_gestures::show_step(ui, field.rect, s.step(base, mods, int));
                s.last = p;
                ui.memory_mut(|m| m.surrender_focus(te_id));
                ui.ctx().set_cursor_icon(egui::CursorIcon::None);
                if ptr.is_some_and(|p| (p.x - s.start.x).abs() + (p.y - s.start.y).abs() > 0.5) {
                    ui.ctx().send_viewport_cmd(egui::ViewportCommand::CursorPosition(s.start));
                    s.last = s.start;
                }
                ui.data_mut(|d| d.insert_temp(vd_id, s));
            } else {
                ui.data_mut(|d| d.remove::<crate::knob_gestures::VSlide>(vd_id));
            }
        }
        // left drag on the value, sideways (as in Gear Photo): the whole bar in about 400 points,
        // Shift 10 times finer, Ctrl 100 times; a click without moving still edits the text. The
        // exact value is kept during the drag, so fine steps add up past the shown decimals.
        let ld_id = te_id.with("ldrag");
        let mut value_drag = false;
        if field.dragged_by(egui::PointerButton::Primary) && !mods.alt {
            let exact = ui.data(|d| d.get_temp::<f32>(ld_id)).unwrap_or(*v);
            let dx = ui.input(|i| i.pointer.delta().x);
            let fine = if mods.command || mods.ctrl { 0.01 } else if mods.shift { 0.1 } else { 1.0 };
            let exact = exact + dx * span.abs() / 400.0 * fine;
            // held at the ends as the value is: dragging back past the end moves it at once
            let exact = if unit || int { exact.clamp(lo, hi) } else { exact };
            ui.data_mut(|d| d.insert_temp(ld_id, exact));
            if dx != 0.0 {
                new_val = Some(fix(exact));
            }
            ui.memory_mut(|m| m.surrender_focus(te_id));
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            value_drag = true;
        } else {
            ui.data_mut(|d| d.remove::<f32>(ld_id));
            if field.hovered() && !focused {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }
        }
        // entry: validated on Enter or when leaving the field; Enter keeps the field, its text
        // selected, so the next value can be typed at once (as in a paint program)
        let mut keep_typing = false;
        if field.lost_focus() && !value_drag && !field.drag_stopped() {
            if let Ok(x) = buf.trim().replace(',', ".").parse::<f32>() {
                new_val = Some(fix(x));
            }
            keep_typing = ui.input(|i| i.key_pressed(egui::Key::Enter));
        }
        if let Some(x) = new_val {
            *v = x;
            buf = fmt(x);
            if let Some(e) = caret_exp {
                let mut st = out.state.clone();
                let at = pos_of(&buf, e);
                st.cursor.set_char_range(Some(CCursorRange::one(CCursor::new(at))));
                st.store(ui.ctx(), te_id);
            }
        }
        if keep_typing {
            field.request_focus();
            let mut st = out.state.clone();
            st.cursor.set_char_range(Some(CCursorRange::two(CCursor::new(0), CCursor::new(buf.chars().count()))));
            st.store(ui.ctx(), te_id);
        }
        if focused || field.has_focus() || keep_typing {
            ui.data_mut(|d| d.insert_temp(buf_id, buf));
        }
        lab.union(field).union(bar)
    });
    // every change (double-click included) is reported: callers working on
    // a copy (uniform scale, center, Crop box…) carry it over
    let mut resp = row.inner;
    if expr.is_some() {
        *v = v0;
    }
    if *v != v0 {
        resp.mark_changed();
    }
    // the setting the assistant's guide points at: orange frame (scrolled into view when it appears)
    if let Some((p, scroll)) = ui.ctx().data(|d| d.get_temp::<(String, bool)>(egui::Id::new(GUIDE_PARAM))) {
        let p = p.trim();
        // (a Kernel or Add-on Task value is a one-number list: its path ends in /0, the tools say /kind/…/values/<name>)
        let hit = anim.as_ref().is_some_and(|(path, _, _)| path == p || path.strip_suffix("/0") == Some(p))
            || label.eq_ignore_ascii_case(p)
            || label.eq_ignore_ascii_case(&crate::i18n::t_dyn(p));
        if hit && !crate::anim_ui::probing() {
            ui.painter().rect_stroke(resp.rect.expand(3.0), 4.0, egui::Stroke::new(2.5, egui::Color32::from_rgb(255, 150, 30)), egui::StrokeKind::Outside);
            crate::guide_ui::spot(ui.ctx(), ui.layer_id(), resp.rect.expand(3.0));
            if scroll {
                resp.scroll_to_me(Some(egui::Align::Center));
            }
        }
    }
    if let Some((path, animated, keyed)) = &anim {
        // another setting of the panel dropped on this row (key button included): copied
        let drop_row = key_btn.as_ref().map_or(resp.rect, |k| resp.rect.union(k.rect));
        crate::knob_gestures::drop_target(ui, drop_row, path);
        if crate::anim_ui::overridden(path) && !crate::anim_ui::probing() {
            ui.painter().circle_filled(lab_rect.left_center() - egui::vec2(7.0, 0.0), 3.5, crate::links_ui::OVERRIDE);
        }
        if expr.is_some() {
            ui.painter().text(lab_rect.left_center() + egui::vec2(2.0, 0.0), egui::Align2::LEFT_CENTER, "=", egui::FontId::proportional(12.0), egui::Color32::from_rgb(130, 160, 240));
        }
        if *v != v0 {
            crate::anim_ui::push(crate::anim_ui::Action::Changed(path.clone(), *v));
        }
        let (prev, next) = crate::anim_ui::neighbours(path);
        let mut dot: Option<egui::Response> = None;
        if let Some(kb) = key_btn.take() {
            let r = kb.rect;
            let parts = [
                // the dot first (Gear: centred 13 px after the field), the arrows either side of it
                egui::Rect::from_min_max(egui::pos2(r.min.x - 7.0, r.min.y), egui::pos2(r.min.x, r.max.y)),
                egui::Rect::from_min_max(r.min, egui::pos2(r.min.x + 14.0, r.max.y)),
                egui::Rect::from_min_max(egui::pos2(r.min.x + 14.0, r.min.y), egui::pos2(r.min.x + 21.0, r.max.y)),
            ];
            let id = ui.make_persistent_id(("key_btn", path.as_str()));
            let d = ui.interact(parts[1], id.with(1), egui::Sense::click_and_drag());
            crate::knob_gestures::drag_source(ui, &d, path, label);
            if !crate::anim_ui::probing() {
                key_dot(ui, &d, *animated, *keyed, expr.is_some());
            }
            if d.clicked() && expr.is_none() {
                crate::anim_ui::push(crate::anim_ui::Action::Toggle(path.clone()));
            }
            // arrows: once the setting has keys, to the previous / next one
            if *animated && expr.is_none() {
                for (k, to, tip) in [(0, prev, t("Previous key")), (2, next, t("Next key"))] {
                    let a = ui.interact(parts[k], id.with(k), if to.is_some() { egui::Sense::click() } else { egui::Sense::hover() });
                    if !crate::anim_ui::probing() {
                        let col = match (to.is_some(), a.hovered()) {
                            (true, true) => egui::Color32::from_rgb(170, 240, 170),
                            (true, false) => egui::Color32::from_rgb(90, 170, 100),
                            _ => egui::Color32::from_gray(70),
                        };
                        key_arrow(ui, parts[k], k == 0, col);
                    }
                    if let Some(f) = to.filter(|_| a.clicked()) {
                        crate::anim_ui::push(crate::anim_ui::Action::Goto(f));
                    }
                    if to.is_some() {
                        a.on_hover_text(tip);
                    }
                }
            }
            dot = Some(d);
        }
        // right-click (knob, label, dot): every animation action
        let reset = std::cell::Cell::new(false);
        let menu = |ui: &mut egui::Ui| {
            let mut act = None;
            if expr.is_none() {
                if crate::guide_ui::button(ui, if *keyed { "Delete key" } else { "Set key" }).clicked() {
                    act = Some(crate::anim_ui::Action::Toggle(path.clone()));
                }
                if ui.add_enabled(prev.is_some(), egui::Button::new(t("Previous key"))).clicked() {
                    act = prev.map(crate::anim_ui::Action::Goto);
                }
                if ui.add_enabled(next.is_some(), egui::Button::new(t("Next key"))).clicked() {
                    act = next.map(crate::anim_ui::Action::Goto);
                }
                if let Some(cur) = crate::anim_ui::interp_here(path) {
                    ui.menu_button(t("Interpolation"), |ui| {
                        for (name, it) in crate::curves_ui::INTERPS {
                            if crate::theme::radio(ui, cur == it, t(name)).clicked() {
                                act = Some(crate::anim_ui::Action::Interp(path.clone(), it));
                            }
                        }
                    });
                }
                if ui.add_enabled(*animated, egui::Button::new(t("Delete animation"))).clicked() {
                    act = Some(crate::anim_ui::Action::Delete(path.clone()));
                }
                ui.separator();
            }
            if ui.button(fill(t("Default value ({})"), &[&default])).clicked() {
                reset.set(true);
                ui.close();
            }
            // linked node: an overridden setting goes back to the master's value
            if crate::anim_ui::overridden(path) && ui.button(t("Revert to master")).clicked() {
                act = Some(crate::anim_ui::Action::Revert(path.clone()));
            }
            // copy the setting's curve, expression or a link to it; paste on another setting
            ui.menu_button(t("Copy / paste"), |ui| {
                for (label, shortcut, what) in [("Copy curve", keys::menu_label(Act::CopyCurve), 0u8), ("Copy expression", keys::menu_label(Act::CopyExpression), 1), ("Copy link", keys::menu_label(Act::CopyLink), 2)] {
                    let enabled = match what {
                        0 => *animated || expr.is_some(),
                        1 => expr.is_some(),
                        _ => true,
                    };
                    if ui.add_enabled(enabled, egui::Button::new(t(label)).shortcut_text(shortcut)).clicked() {
                        act = Some(crate::anim_ui::Action::Copy(path.clone(), what));
                    }
                }
                if ui.add_enabled(crate::anim_copy::get().is_some(), egui::Button::new(t("Paste")).shortcut_text(keys::menu_label(Act::Paste))).clicked() {
                    act = Some(crate::anim_ui::Action::PasteCopied(path.clone()));
                }
            });
            // a scene with views: a value of its own in one view, or the shared value again
            let views = crate::anim_ui::scene_views();
            if !views.is_empty() {
                let split = crate::anim_ui::split_views(path);
                ui.menu_button(t("Split off view"), |ui| {
                    for v in views.iter().filter(|v| !split.contains(v)) {
                        if ui.button(v.as_str()).clicked() {
                            act = Some(crate::anim_ui::Action::SplitView(path.clone(), v.clone()));
                        }
                    }
                });
                if !split.is_empty() {
                    ui.menu_button(t("Unsplit view"), |ui| {
                        for v in &split {
                            if ui.button(v.as_str()).clicked() {
                                act = Some(crate::anim_ui::Action::UnsplitView(path.clone(), Some(v.clone())));
                            }
                        }
                        if ui.button(t("All views")).clicked() {
                            act = Some(crate::anim_ui::Action::UnsplitView(path.clone(), None));
                        }
                    });
                }
            }
            if let Some(a) = act {
                crate::anim_ui::push(a);
                ui.close();
                return;
            }
            let act = if expr.is_some() {
                if crate::guide_ui::button(ui, "Edit expression…").clicked() {
                    Some(crate::anim_ui::Action::EditExpr(path.clone()))
                } else if crate::guide_ui::button(ui, "Remove expression").clicked() {
                    Some(crate::anim_ui::Action::RemoveExpr(path.clone()))
                } else {
                    None
                }
            } else if crate::guide_ui::button(ui, "Add expression…").clicked() {
                Some(crate::anim_ui::Action::EditExpr(path.clone()))
            } else {
                None
            };
            if let Some(a) = act {
                crate::anim_ui::push(a);
                ui.close();
                return;
            }
            // copy this setting, paste one copied (what dragging one onto another does)
            crate::knob_gestures::menu(ui, path, label);
        };
        resp.context_menu(menu);
        if let Some(l) = &lab_click {
            l.context_menu(menu);
        }
        if let Some(d) = dot {
            let d = d.on_hover_text(if expr.is_some() {
                t("Driven by an expression (right-click to edit or remove it)")
            } else if *keyed {
                t("Key at this frame: click to delete it (right-click: more)")
            } else {
                t("Click: set a key at this frame (right-click: more)")
            });
            d.context_menu(menu);
        }
        if reset.get() {
            *v = default;
            crate::anim_ui::push(crate::anim_ui::Action::Changed(path.clone(), default));
        }
    }
    let mut tip = fill(
        t("Wheel on the value: ±1 (Shift: ±0.1, Ctrl: ±0.01)\nDrag the value sideways: the whole bar in about 400 px (Shift: 10 times finer, Ctrl: 100 times)\nMiddle-drag: virtual slider, the whole bar in about 800 px (Shift: 10 times faster)\nAlt+drag: virtual slider 10 times finer (Alt+Shift: normal speed)\nVirtual slider with Ctrl held: up / down changes its step by powers of ten\nIn the field: ↑ ↓ or wheel = digit after the cursor (↑ ↓ with Shift: ×10, Alt: ×0.1)\nDrag the label or the key button onto another setting: copy the value (Shift: the animation, Ctrl: link by expression)\nDouble-click the bar: default ({})\nAlt+click the label: keyframe · Ctrl+Shift+click: remove the animation"),
        &[&default],
    );
    if anim.is_some() {
        tip = format!("{tip}\n{}", t("Right-click: add, edit or remove an expression"));
    }
    if let Some((src, err)) = &expr {
        let why = err.as_deref().map(|e| format!("\n{}", crate::i18n::t_dyn(e))).unwrap_or_default();
        tip = format!("{}: {src}{why}\n\n{tip}", t("Expression"));
    }
    resp.on_hover_text(tip)
}


/// Viewer inputs always shown in the viewer bar; the others (5 to 9) once in use.
const ALWAYS_SHOWN_INPUTS: usize = 4;

impl App {
    /// Viewer bar: inputs 1-4, layer, channels, OCIO, exposure, zoom.
    /// A Cryptomatte node with no layer chosen whose source carries Cryptomattes: the first one
    /// (in the same history step as the creation or the connection).
    fn crypto_autofill(&mut self) {
        let g = &self.engine.graph;
        let empty: Vec<usize> = g
            .ids()
            .filter(|i| !self.graph_ui.locked.contains_key(i))
            .filter(|&i| matches!(g.get(i).map(|n| &n.kind), Some(NodeKind::Cryptomatte { layer, .. }) if layer.is_empty()))
            .collect();
        let todo: Vec<(usize, String)> = empty.into_iter().filter_map(|i| Some((i, self.engine.crypto_manifests(i).first()?.layer.clone()))).collect();
        for (i, l) in todo {
            if let Some(NodeKind::Cryptomatte { layer, .. }) = self.engine.graph.get_mut(i).map(|n| &mut n.kind) {
                *layer = l;
            }
        }
    }

    /// Viewer inputs 1 to 4 (click: toggle, right-click: lock to the node).
    /// The viewer inputs 1-4 as pills, the active one in the accent; `names`: each with the name
    /// of its node (the info bar shows the numbers only, as the Gear boards: the name is in the
    /// tooltip and at the top of the viewer).
    fn viewer_inputs(&mut self, ui: &mut egui::Ui, names: bool) {
        // Gear board Adam_08: a viewer in use is a pill with its node's name (the active one in
        // accent), an empty one only its number in a hollow circle; 6 px between them
        let _ = names;
        let pal = crate::gear_theme::look().pal;
        let num_f = egui::FontId::proportional(11.0);
        let name_f = egui::FontId::proportional(12.0);
        ui.spacing_mut().item_spacing.x = 6.0;
        // the room of the widest the pills can be (one named, cut at 110 px, the others empty):
        // what follows them in the bar (frame, transport) stays in place whatever the names
        // several viewers: which one this is, the others, New Viewer (viewers.rs)
        self.viewers_pill(ui);
        let x0 = ui.cursor().min.x;
        let reserved = (3.0 + 18.0 + 6.0 + 110.0 + 10.0) + (ALWAYS_SHOWN_INPUTS - 1) as f32 * (18.0 + 6.0) + 6.0;
        for k in 0..adam_engine::VIEWER_INPUTS {
            let name = self.engine.graph.viewer[k].and_then(|i| self.engine.graph.get(i)).map(|n| n.name.clone());
            let locked = self.engine.graph.viewer_locked[k];
            let on = self.engine.graph.viewer_active == k;
            // inputs 5 to 9 only once in use (the bar keeps its width)
            if k >= ALWAYS_SHOWN_INPUTS && name.is_none() && !on && !locked {
                continue;
            }
            let shown = name.as_ref().map(|n| if locked { format!("🔒 {n}") } else { n.clone() });
            let (fill, ink, ring) = if on { (pal.accent, pal.on_accent, egui::Color32::from_black_alpha(46)) } else { (pal.raised, pal.ink, pal.line) };
            let resp = if let Some(text) = &shown {
                // the name cut by "…" past 110 px
                let mut job = egui::text::LayoutJob::simple_singleline(text.clone(), name_f.clone(), ink);
                job.wrap = egui::text::TextWrapping { max_width: 110.0, max_rows: 1, break_anywhere: true, overflow_character: Some('…') };
                let g = ui.painter().layout_job(job);
                let (r, resp) = ui.allocate_exact_size(egui::vec2(3.0 + 18.0 + 6.0 + g.size().x + 10.0, 24.0), egui::Sense::click());
                let p = ui.painter();
                p.rect_filled(r, egui::CornerRadius::same(255), fill);
                let c = egui::pos2(r.min.x + 3.0 + 9.0, r.center().y);
                p.circle_filled(c, 9.0, ring);
                p.text(c, egui::Align2::CENTER_CENTER, (k + 1).to_string(), num_f.clone(), ink);
                p.galley(egui::pos2(r.min.x + 27.0, r.center().y - g.size().y * 0.5), g, ink);
                resp
            } else {
                let (r, resp) = ui.allocate_exact_size(egui::vec2(18.0, 24.0), egui::Sense::click());
                let p = ui.painter();
                let c = r.center();
                if on {
                    p.circle_filled(c, 9.0, pal.accent);
                    p.text(c, egui::Align2::CENTER_CENTER, (k + 1).to_string(), num_f.clone(), pal.on_accent);
                } else {
                    p.circle_stroke(c, 8.5, egui::Stroke::new(1.0, pal.line));
                    p.text(c, egui::Align2::CENTER_CENTER, (k + 1).to_string(), num_f.clone(), pal.ink_faint);
                }
                resp
            };
            let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
            if resp.clicked() {
                self.engine.graph.viewer_active = k;
                self.graph_ui.viewed = self.engine.graph.viewed();
            }
            // middle click: go to the node connected to this input in the graph
            // GEAR_COMP_TEST_FOCUS_INPUT=<n>: simulated middle click on input n at 25 s (tests)
            let test = std::env::var("GEAR_COMP_TEST_FOCUS_INPUT").ok().and_then(|v| v.parse::<usize>().ok()) == Some(k + 1) && {
                static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                ui.input(|i| i.time) > 25.0 && !DONE.swap(true, std::sync::atomic::Ordering::SeqCst)
            };
            if resp.middle_clicked() || test {
                if let Some(id) = self.engine.graph.viewer[k].filter(|&i| self.engine.graph.get(i).is_some()) {
                    self.graph_ui.focus_node(id);
                }
            }
            let tip = t("Click: show this input · middle-click: go to its node in the graph · right-click: lock");
            let resp = match &name {
                Some(n) => resp.on_hover_text(format!("{n}
{tip}")),
                None => resp.on_hover_text(tip),
            };
            // right-click: lock the input to its node
            resp.context_menu(|ui| {
                let txt = if locked { t("🔓 Unlock") } else { t("🔒 Lock to this node") };
                if ui.add_enabled(locked || name.is_some(), egui::Button::new(txt)).clicked() {
                    self.engine.graph.viewer_locked[k] = !locked;
                    ui.close();
                }
            });
        }
        let used = ui.cursor().min.x - x0;
        if used < reserved {
            ui.add_space(reserved - used);
        }
    }

    fn viewer_bar(&mut self, ui: &mut egui::Ui) {
        let layers = match self.graph_ui.viewed {
            Some(id) => self.engine.graph.layers(id, &self.engine.sources),
            None => vec![],
        };
        let pal = crate::gear_theme::look().pal;
        let (w, h) = self.viewed_size();
        let viewed_name = self.graph_ui.viewed.and_then(|id| self.engine.graph.get(id)).map(|n| n.name.clone()).unwrap_or("-".into());
        let channel_name = ["RGB", "R", "G", "B", "A", "Y"][(self.channel as usize).min(5)];
        let display_name = match self.display_mode {
            2 => format!("OCIO {}", self.ocio_view),
            1 => "sRGB".to_string(),
            _ => t("linear").to_string(),
        };
        // the whole bar folded (Gear): one line that says what is shown, a click unfolds it
        let all_id = egui::Id::new("vb_all_folded");
        let mut all_folded = ui.ctx().data_mut(|d| *d.get_persisted_mut_or(all_id, false));
        if all_folded {
            let mut summary = format!("{viewed_name} · {} · {channel_name} · {display_name} · expo {:.1} · γ {:.1}", self.layer, self.exposure, self.review.gamma);
            if self.prefs.proxy_enabled && self.proxy > 0 {
                summary.push_str(&format!(" · proxy {}", ["1", "1/2", "1/4", "1/8"][(self.proxy as usize).min(3)]));
            }
            ui.horizontal(|ui| {
                let r = egui::Frame::new()
                    .fill(pal.sunken)
                    .corner_radius(255)
                    .inner_margin(egui::Margin::symmetric(12, 5))
                    .show(ui, |ui| ui.add(egui::Label::new(egui::RichText::new(&summary).color(pal.ink_muted)).truncate()))
                    .response
                    .interact(egui::Sense::click());
                let more = crate::icons::button(ui, "chevron-bas", 12.0, t("Show the viewer bar"));
                if r.on_hover_text(t("Show the viewer bar")).on_hover_cursor(egui::CursorIcon::PointingHand).clicked() || more.clicked() {
                    all_folded = false;
                }
            });
            ui.ctx().data_mut(|d| d.insert_persisted(all_id, all_folded));
            return;
        }
        // the groups flow like words (Gear): each on the current row if it fits whole (8 px
        // apart), else on the next; rows of 30 px, 9 px apart; room kept on the right for the
        // button that folds the whole bar
        let full = ui.max_rect();
        let top = ui.cursor().top();
        ui.horizontal_wrapped(|ui_bar| {
        ui_bar.set_max_width(full.width() - 36.0);
        ui_bar.spacing_mut().item_spacing = egui::vec2(8.0, 9.0);
        // Input: the node in the viewer and its size, its layer, the channels
        bar_group(ui_bar, "vb_image", t("Input"), |ui| {
            // viewer inputs: bottom left, in the info bar (here if it is turned off)
            if self.prefs.viewer_inputs_at != 1 && !self.info_shown() {
                self.viewer_inputs(ui, true);
            }
            // the node in the viewer and its size (a pill with the node's colour); without one, say so
            if let Some(n) = self.graph_ui.viewed.and_then(|id| self.engine.graph.get(id)) {
                let col = n.color.map(|c| egui::Color32::from_rgb(c[0], c[1], c[2])).unwrap_or_else(|| graph_ui::kind_color(&n.kind));
                egui::Frame::new().fill(pal.sunken).corner_radius(255).inner_margin(egui::Margin::symmetric(10, 3)).show(ui, |ui| {
                    let (dot, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
                    ui.painter().circle_filled(dot.center(), 4.0, col);
                    // a long name cut by "…" past 160 px (the whole name on hover): the bar
                    // keeps its layout whatever the node is called
                    let mut job = egui::text::LayoutJob::simple_singleline(viewed_name.clone(), egui::TextStyle::Body.resolve(ui.style()), pal.ink);
                    job.wrap = egui::text::TextWrapping { max_width: 160.0, max_rows: 1, break_anywhere: true, overflow_character: Some('…') };
                    // laid out here: a Label given the job would widen it to the row's room
                    let g = ui.painter().layout_job(job);
                    ui.add(egui::Label::new(g).selectable(false));
                    ui.label(egui::RichText::new(format!("{w}×{h}")).monospace().color(pal.ink_muted));
                });
            } else {
                ui.weak(t("no node in the viewer"));
            }
            // rgba pinned at the top, outside the scrolled list: always in reach, whatever layer
            // the list scrolls to; then the node's own layers (a Render3D's passes), then those
            // coming from its input, with a scroll bar always shown
            let input_layers: Vec<String> = self.graph_ui.viewed.and_then(|v| self.engine.graph.passthrough(v)).map(|i| self.engine.graph.layers(i, &self.engine.sources).into_iter().map(|l| l.name).collect()).unwrap_or_default();
            let r3 = self.graph_ui.viewed.and_then(|v| self.engine.graph.get(v)).is_some_and(|n| matches!(n.kind, NodeKind::Render3D(_)));
            let own = |l: &adam_engine::LayerDesc| !input_layers.contains(&l.name) || (r3 && adam_engine::geo3d::r3_pass(&l.name).is_some());
            layer_menu(ui, &mut self.layer, &layers, own);
            // 3D view: free, or through a Camera of the graph
            if let Some(v) = self.view3d.as_mut() {
                let g = &self.engine.graph;
                let cams: Vec<(usize, String)> = g.ids().filter_map(|id| g.get(id).filter(|n| matches!(n.kind, NodeKind::Camera(_))).map(|n| (id, n.name.clone()))).collect();
                if v.through.is_some_and(|c| !cams.iter().any(|(id, _)| *id == c)) {
                    v.through = None;
                }
                let shown = v.through.and_then(|c| cams.iter().find(|(id, _)| *id == c)).map_or(t("free view").to_string(), |(_, n)| n.clone());
                crate::combo::show(ui, egui::ComboBox::from_id_salt("view3d_cam").selected_text(shown), |ui| {
                    crate::combo::value(ui, &mut v.through, None, t("free view"));
                    for (id, name) in &cams {
                        crate::combo::value(ui, &mut v.through, Some(*id), name);
                    }
                })
                .response
                .on_hover_text(t("Look through a camera (any move goes back to the free view, from where it stands)."));
            }
            let chans: Vec<(u32, &str)> = ["RGB", "R", "G", "B", "A", "Y"].iter().enumerate().map(|(i, n)| (i as u32, *n)).collect();
            crate::theme::segmented(ui, &mut self.channel, &chans, false);
        });
        // Display: transform, display and view, exposure, gamma
        bar_group(ui_bar, "vb_display", t("Display"), |ui| {
            let mut modes: Vec<(u32, &str)> = vec![(0, t("linear")), (1, "sRGB")];
            if self.ocio.is_some() {
                modes.push((2, "OCIO"));
            }
            crate::theme::segmented(ui, &mut self.display_mode, &modes, false);
            if self.display_mode == 2 {
                let displays = self.ocio.as_ref().map(|o| o.displays.clone()).unwrap_or_default();
                let before = (self.ocio_display.clone(), self.ocio_view.clone());
                // (a bounded room: the name is cut instead of widening the bar)
                ui.allocate_ui(egui::vec2(150.0, ui.spacing().interact_size.y), |ui| {
                    crate::combo::show(ui, egui::ComboBox::from_id_salt("odisp").selected_text(&self.ocio_display).width(150.0).truncate(), |ui| {
                        for (d, _) in &displays {
                            crate::combo::value(ui, &mut self.ocio_display, d.clone(), d);
                        }
                    })
                    .response
                    .on_hover_text(&self.ocio_display);
                });
                let views = displays.iter().find(|(d, _)| *d == self.ocio_display).map(|(_, v)| v.clone()).unwrap_or_default();
                if self.ocio_view.is_empty() || before.0 != self.ocio_display && !views.contains(&self.ocio_view) {
                    self.ocio_view = views.first().cloned().unwrap_or_default();
                }
                ui.allocate_ui(egui::vec2(150.0, ui.spacing().interact_size.y), |ui| {
                    crate::combo::show(ui, egui::ComboBox::from_id_salt("oview").selected_text(&self.ocio_view).width(150.0).truncate(), |ui| {
                        for v in &views {
                            crate::combo::value(ui, &mut self.ocio_view, v.clone(), v);
                        }
                    })
                    .response
                    .on_hover_text(&self.ocio_view);
                });
                if before != (self.ocio_display.clone(), self.ocio_view.clone()) {
                    self.lut_dirty = true;
                }
            }
            value_pill(ui, "Expo", &mut self.exposure, -8.0..=8.0, 0.0, 0.02, 1).on_hover_text(t("Viewer exposure in stops (drag, or type a value; double-click: back to 0)."));
            value_pill(ui, "Gamma", &mut self.review.gamma, 0.2..=4.0, 1.0, 0.01, 1)
                .on_hover_text(t("Display gamma, applied after the display transform (viewer only). Double-click on the bar: back to 1."));
        });
        let mut ab = false;
        // Analysis: zebras, false colour, A/B compare
        bar_group(ui_bar, "vb_check", t("Analysis"), |ui| {
            self.review.overlay_bar(ui);
            let r = ui.selectable_label(self.compare.on, t("A/B")).on_hover_text(t("Compare (C): with the previous version of the Read, else with another viewer input. Its bar at the top of the viewer chooses B and the mode."));
            crate::guide_ui::mark_response(ui, "A/B compare", &r);
            ab = r.clicked();
        });
        // Views: the view shown, the stereo display (a scene with views), the scene views window
        let mut view_cmd = None;
        bar_group(ui_bar, "vb_views", t("Views"), |ui| {
            view_cmd = self.stereo.bar(ui, &self.engine);
        });
        if let Some(c) = self.stereo.window(&ui_bar.ctx().clone(), &self.engine).or(view_cmd) {
            stereo_ui::apply(c, &mut self.engine);
        }
        if ab {
            if let Some(m) = self.compare.toggle(&mut self.engine, self.graph_ui.selected) {
                self.message = m;
                self.msg_at = ui_bar.input(|i| i.time);
                self.graph_ui.viewed = self.engine.graph.viewed();
            }
        }
        // Guides: composition guides and aspect mask
        bar_group(ui_bar, "vb_frame", t("Guides"), |ui| {
            // composition guides, drawn on the viewed image (up / down arrows on the menu)
            let guide_before = (self.prefs.view_guide, self.prefs.view_guide_grid, self.prefs.view_guide_orient);
            let gk = (self.prefs.view_guide as usize).min(geo_ui::GUIDE_CHOICES.len() - 1);
            crate::combo::show(ui, egui::ComboBox::from_id_salt("vguide").selected_text(t(geo_ui::GUIDE_CHOICES[gk])), |ui| {
                for (k, name) in geo_ui::GUIDE_CHOICES.iter().enumerate() {
                    crate::combo::value(ui, &mut self.prefs.view_guide, k as u32, t(name));
                }
            })
            .response
            .on_hover_text(t("Composition guides on the image (display only). Mouse over the menu: up / down arrows to go through them."));
            if self.prefs.view_guide == 3 {
                crate::numfield::add(ui, egui::DragValue::new(&mut self.prefs.view_guide_grid).range(2..=24).suffix(" ×"));
            }
            if matches!(self.prefs.view_guide, 5 | 6) && ui.button("↻").on_hover_text(t("↻ rotate spiral / triangles")).clicked() {
                self.prefs.view_guide_orient = (self.prefs.view_guide_orient + 1) % 4;
            }
            // aspect mask (2.39, 1.85…) and how dark it shades
            let mask_before = (self.prefs.view_mask, self.prefs.view_mask_dark);
            let mk = (self.prefs.view_mask as usize).min(geo_ui::MASK_CHOICES.len() - 1);
            let r = crate::combo::show(ui, egui::ComboBox::from_id_salt("vmask").selected_text(t(geo_ui::MASK_CHOICES[mk].0)), |ui| {
                for (k, (name, _)) in geo_ui::MASK_CHOICES.iter().enumerate() {
                    crate::combo::value(ui, &mut self.prefs.view_mask, k as u32, t(name));
                }
            });
            guide_ui::mark_response(ui, "aspect mask", &r.response);
            r.response.on_hover_text(t("Aspect mask on the image (display only): the picture outside 2.39:1, 1.85:1, 16:9 or 4:3 is shaded."));
            if self.prefs.view_mask > 0 {
                let mut pc = self.prefs.view_mask_dark * 100.0;
                let r = crate::numfield::add(ui, egui::DragValue::new(&mut pc).range(0.0..=100.0).speed(0.5).suffix(" %")).on_hover_text(t("Mask darkness (100 %: black)."));
                guide_ui::mark_response(ui, "mask darkness", &r);
                self.prefs.view_mask_dark = pc / 100.0;
            }
            if guide_before != (self.prefs.view_guide, self.prefs.view_guide_grid, self.prefs.view_guide_orient) || mask_before != (self.prefs.view_mask, self.prefs.view_mask_dark) {
                self.prefs.save();
            }
        });
        // Annotate
        bar_group(ui_bar, "vb_annot", t("Annotate"), |ui| {
            let (frame, seq) = (self.engine.graph.frame, self.tl_range.is_some());
            self.annot.bar(ui, &mut self.engine.graph.annotations, frame, seq);
        });
        });
        // fold the whole bar: a round button at the right end of its first row
        let b = egui::Rect::from_min_size(egui::pos2(full.right() - 28.0, top + 2.0), egui::vec2(26.0, 26.0));
        ui.painter().circle_filled(b.center(), 13.0, pal.sunken);
        // (a child that takes no room: the viewer goes on under the bar's last row)
        let mut fold = ui.new_child(egui::UiBuilder::new().max_rect(b));
        if crate::icons::button(&mut fold, "chevron-haut", 12.0, t("Fold the viewer bar to one line")).clicked() {
            ui.ctx().data_mut(|d| d.insert_persisted(all_id, true));
        }
    }

    /// The info bar's controls, right to left (Gear): 1:1, Fit, zoom, playback resolution, proxy,
    /// render region.
    /// The info bar's controls, from the right: 1:1, Fit, the level / ms (when shown), the zoom in
    /// a pill, then the Playback group (Region, proxy, playback resolution), folded on its name
    /// when the room runs out (a click opens it). Returns the width of all but the level and the
    /// group.
    fn info_controls(&mut self, ui: &mut egui::Ui, level: Option<(&str, f32)>, lecture_open: bool) -> f32 {
        let pal = crate::gear_theme::look().pal;
        // the zoom group: one `sunken` pill holding the zoom (`ink`), the level / ms, then Fit and
        // 1:1 as small `raised` pills (laid out from the right)
        let mut level_used = 0.0;
        // 1 px above and under its row of 20: the bar's line of 22. With 2 it was 24, taller than
        // the line: every control of this side of the bar sat 1 px lower than the other side's,
        // and the pills lost their last 2 px to the line's edge
        let zoom_pill = egui::Frame::new().fill(pal.sunken).corner_radius(255).inner_margin(egui::Margin { left: 10, right: 2, top: 1, bottom: 1 }).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                ui.spacing_mut().button_padding = egui::vec2(8.0, 1.0);
                let small = |s: &str| egui::Button::new(egui::RichText::new(s).monospace().size(11.0).color(pal.ink_muted)).fill(pal.raised).corner_radius(255);
                if ui.add(small("1:1")).on_hover_text(t("Shows the image at its real size, one pixel per pixel (H)")).clicked() {
                    self.scale = 1.0;
                }
                if ui.add(small("Fit")).on_hover_text(t("Fits the image in the viewer (F, or middle double-click)")).clicked() {
                    self.fit_pending = true;
                }
                if ui.add(small("Fill")).on_hover_text(t("Fills the viewer with the image, cut on one side (Shift+H)")).clicked() {
                    self.viewer_zoom.pending = Some(bookmarks::ZoomReq::Fill);
                }
                let locked = self.viewer_zoom.lock;
                let lock = egui::Button::new(egui::RichText::new("Lock").monospace().size(11.0).color(if locked { pal.on_accent } else { pal.ink_muted }))
                    .fill(if locked { pal.accent } else { pal.raised })
                    .corner_radius(255);
                if ui.add(lock).on_hover_text(t("Locks the zoom: a new image or a scene opened keeps it (Alt+Z)")).clicked() {
                    self.toggle_zoom_lock();
                }
                ui.add_space(4.0);
                // the level / ms and the zoom in rooms of fixed width (Gear: nothing moves)
                let font = egui::FontId::monospace(11.0);
                let fixed = |ui: &mut egui::Ui, text: &str, col: egui::Color32, w: f32| {
                    let (r, _) = ui.allocate_exact_size(egui::vec2(w, 16.0), egui::Sense::hover());
                    ui.painter().text(egui::pos2(r.right(), r.center().y), egui::Align2::RIGHT_CENTER, text, font.clone(), col);
                };
                if let Some((l, w)) = level {
                    let before = ui.min_rect().width();
                    fixed(ui, l, pal.ink_muted, w);
                    ui.add_space(6.0);
                    level_used = ui.min_rect().width() - before;
                }
                let zoom = zoom_label(self.scale, self.had_image);
                let zw = ui.painter().layout_no_wrap(zoom.clone(), font.clone(), pal.ink).size().x.max(ui.painter().layout_no_wrap("1600 %".into(), font.clone(), pal.ink).size().x);
                fixed(ui, &zoom, pal.ink, zw);
            });
        })
        .response
        .rect;
        // the pill's own width. It was read from how much the row grew, which holds the gap to
        // the counter before the pill (RAM, GPU, channels) when one shows and not when none does:
        // 10 px more or less from one frame to the next. With the room for the counters inside
        // those 10 px (a wider frame field, in seconds or timecode, is enough), they fitted, were
        // shown, no longer fitted, were hidden, fitted again: the bar flickered on every frame.
        let core = zoom_pill.width() - level_used;
        // the Playback group: an outlined pill, its chevron to fold it; folded, its name
        let lid = egui::Id::new("info_playback_group");
        // Its controls are a row of the bar like the others, centred on the bar's line; the thread
        // is then drawn around them over exactly the line's height (22 px), as the zoom pill beside
        // it is. As a frame holding the row it was 26 px in a line of 22, started at the line's
        // top and ran under it: its bottom thread was cut, its texts lower than their neighbours'.
        // (the row runs from the right: 10 px inside the thread's right end, 6 inside its left)
        ui.add_space(10.0);
        let g = {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let mut toggle = false;
                if lecture_open {
                let levels = ["1", "1/2", "1/4", "1/8"];
                // playback: automatic or forced resolution (only with a sequence / a clip)
                if self.tl_range.is_some() {
                    let auto = fill(t("Auto ({})"), &[&levels[self.play_auto.min(3) as usize]]);
                    let shown = if self.prefs.play_level < 0 { auto.clone() } else { levels[(self.prefs.play_level as usize).min(3)].to_string() };
                    let before = self.prefs.play_level;
                    crate::combo::show(ui, egui::ComboBox::from_id_salt("play_level").width(84.0).selected_text(shown), |ui| {
                        crate::combo::value(ui, &mut self.prefs.play_level, -1, &auto);
                        for (k, name) in levels.iter().enumerate() {
                            crate::combo::value(ui, &mut self.prefs.play_level, k as i32, *name);
                        }
                    });
                    if before != self.prefs.play_level {
                        self.prefs.save();
                    }
                    crate::guide_ui::label(ui, "playback").on_hover_text(t("Resolution used while playing (stopped: always full resolution). Auto: starts at 1/2 and goes down to 1/4, then 1/8, when the frame rate does not keep up."));
                }
                // proxy: 1, 1/2, 1/4, 1/8 (Ctrl+P), the word in the accent when active; hidden if disabled
                // in the preferences
                if self.prefs.proxy_enabled {
                    let before = self.proxy;
                    crate::combo::show(ui, egui::ComboBox::from_id_salt("proxy_level").width(46.0).selected_text(levels[(self.proxy as usize).min(3)]), |ui| {
                        for (k, name) in levels.iter().enumerate() {
                            crate::combo::value(ui, &mut self.proxy, k as u32, *name);
                        }
                    });
                    if self.proxy != before && self.proxy > 0 {
                        self.proxy_last = self.proxy;
                    }
                    ui.label(egui::RichText::new(t("proxy")).strong().color(if self.proxy > 0 { pal.accent } else { pal.ink_muted }))
                        .on_hover_text(t("Viewer computed at a lower resolution: less video memory, faster. Colours unchanged; grain and fine detail are judged at full resolution. Exports are always full resolution. Ctrl+P: on / off."));
                }
                    self.region.bar(ui);
                    if crate::icons::button(ui, "chevron-gauche", 10.0, t("Fold these tools")).clicked() {
                        toggle = true;
                    }
                } else {
                    let r = ui.add(egui::Label::new(egui::RichText::new(t("Playback")).size(11.0).color(pal.ink_muted)).sense(egui::Sense::click())).on_hover_text(t("Region, proxy, playback resolution"));
                    let c = crate::icons::button(ui, "chevron-gauche", 10.0, t("Show these tools"));
                    toggle = r.clicked() || c.clicked();
                }
                toggle
            })
        };
        ui.add_space(6.0);
        let pill = egui::Rect::from_x_y_ranges((g.response.rect.left() - 6.0)..=(g.response.rect.right() + 10.0), ui.max_rect().y_range());
        ui.painter().rect_stroke(pill, egui::CornerRadius::same(255), egui::Stroke::new(1.0, pal.line), egui::StrokeKind::Inside);
        // (with the gap to the zoom pill, as the counters are counted with theirs)
        let group_w = pill.width() + ui.spacing().item_spacing.x;
        ui.data_mut(|d| {
            d.insert_temp(lid.with(lecture_open), group_w);
            if g.inner {
                d.insert_temp(lid.with("mode"), if lecture_open { 2u8 } else { 1u8 });
            }
        });
        core
    }

    /// Viewer image (and sequence timeline).
    /// Info bar at the bottom of the viewer: channels, position of the pixel under the
    /// mouse, its rgba values (before display color) and H S V L. Right-click: unit.
    fn info_bar(&mut self, ui: &mut egui::Ui, resp: &egui::Response, rect: egui::Rect, band: egui::Rect, ppp: f32) {
        // Gear: the band under the image, its contents in a line of 22 px centred between the
        // image and the card's edge (the band, then the card's own padding under it), 14 px from
        // the card's sides. The line was 10 px under the image, from when the card kept 9 px
        // under its contents: with 4, the pills sat on the card's edge, their bottom cut.
        let room = band.height() + crate::theme::CARD_PAD_BOTTOM;
        let top = band.min.y + ((room - 22.0) * 0.5).floor().max(0.0);
        let bar = egui::Rect::from_min_max(egui::pos2(band.min.x - 2.0, top), egui::pos2(band.max.x - 4.0, top + 22.0));
        let viewed = self.graph_ui.viewed;
        let now = ui.input(|i| i.time);
        // GEAR_COMP_TEST_PIXEL=x,y: that pixel of the image read as if under the mouse (captures)
        let test_pixel = std::env::var("GEAR_COMP_TEST_PIXEL").ok().and_then(|v| v.split_once(',').and_then(|(x, y)| Some((x.trim().parse::<u32>().ok()?, y.trim().parse::<u32>().ok()?))));
        // pixel under the mouse (image coordinates, full resolution)
        let at = if test_pixel.is_some() { test_pixel } else { resp.hover_pos().and_then(|p| {
            // (side by side: each half shows the middle of the view; only one compare is on)
            let p = self.compare.image_point(rect, p);
            let ix = (self.view_x + (p.x - rect.min.x) * ppp * self.scale) / self.v2d.par.max(0.01);
            let iy = self.view_y + (p.y - rect.min.y) * ppp * self.scale;
            let (w, h) = viewed.map(|v| self.engine.graph.size(v, &self.engine.sources)).unwrap_or((0, 0));
            (ix >= 0.0 && iy >= 0.0 && (ix as u32) < w && (iy as u32) < h).then_some((ix as u32, iy as u32))
        }) };
        let key = viewed.zip(at).map(|(v, (x, y))| (v, x, y));
        // read: on each new pixel, and four times per second in place (the image may
        // change); not during playback or brushing
        let busy = self.timeline.playing != 0 || self.brush.stroking;
        if let (Some((v, x, y)), false) = (key, busy) {
            if key != self.pix_at || now - self.pix_t > 0.25 {
                // viewed layer: computed (half); in float (P, depth…), read at the source
                self.pix_val = if self.engine.layer_is_float(v, &self.layer) {
                    self.engine.sample_layer(v, &self.layer, x, y)
                } else {
                    self.engine.sample_node_level(v, &self.layer, x, y, self.last_level)
                };
                // A/B compare: B's value at the same pixel
                self.compare.pix_b = self.compare.b_input_node(&self.engine.graph).and_then(|b| self.engine.sample_node_level(b, RGBA, x, y, self.last_level));
                self.pix_at = key;
                self.pix_t = now;
            }
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
        }
        if key.is_none() {
            self.pix_at = None;
        }
        let mode = self.prefs.viewer_info_mode;
        let layers = viewed.map(|v| self.engine.graph.layers(v, &self.engine.sources).len()).unwrap_or(0);
        // the R G B letters: bright on dark; darker on light (4.5:1 or more on its cards, Gear)
        let chan_rgb = if crate::gear_theme::look().dark {
            [egui::Color32::from_rgb(255, 110, 110), egui::Color32::from_rgb(120, 230, 120), egui::Color32::from_rgb(120, 160, 255)]
        } else {
            [egui::Color32::from_rgb(0xc0, 0x39, 0x2b), egui::Color32::from_rgb(0x2e, 0x7d, 0x32), egui::Color32::from_rgb(0x3b, 0x5b, 0xcc)]
        };
        let font = egui::FontId::monospace(11.0);
        let put = |job: &mut egui::text::LayoutJob, s: &str, c: egui::Color32| job.append(s, 0.0, egui::TextFormat::simple(font.clone(), c));
        let pal = crate::gear_theme::look().pal;
        let grey = pal.ink_muted;
        let white = pal.ink;
        // Gear: nothing in the bar moves with the mouse. Every value sits in a room as wide as its
        // longest form (mono, right-aligned): the pixel block on the right edge, the views and the
        // transport at fixed places on the left, the controls and counters in between; when the
        // width runs out, whole blocks go: channels, GPU, RAM, level / ms, then the Playback group
        // folds
        let mono_w = |s: &str| ui.painter().layout_no_wrap(s.to_string(), font.clone(), grey).size().x;
        let vw = match mode {
            1 => 4,
            2 => 6,
            _ => 7,
        };
        let dash = format!("{:>vw$}", "–");
        let fmt = |v: f32| -> String {
            match mode {
                1 => format!("{:>4}", (v * 255.0).round() as i64),
                2 => {
                    if v > 0.0 {
                        format!("{:>+6.2}", (v / 0.18).log2())
                    } else {
                        "  -inf".into()
                    }
                }
                _ => format!("{:>7.4}", v),
            }
        };
        let pix = self.pix_at.and(self.pix_val).zip(self.pix_at);
        let chans = [("R", chan_rgb[0]), ("G", chan_rgb[1]), ("B", chan_rgb[2]), ("A", grey)];
        let mut job = egui::text::LayoutJob::default();
        match pix {
            Some((_, (_, x, y))) => put(&mut job, &format!("x {x:>5} y {y:>5}"), grey),
            None => put(&mut job, &format!("x {:>5} y {:>5}", "–", "–"), grey),
        }
        for (k, (name, col)) in chans.into_iter().enumerate() {
            // one space before the letter: the value's room holds its own (sign) space
            put(&mut job, &format!(" {name}"), col);
            put(&mut job, &pix.map_or(dash.clone(), |(c, _)| fmt(c[k])), white);
        }
        // A/B compare: B's values at the same pixel, after a bar (as fixed as A's)
        if self.compare.b_input_node(&self.engine.graph).is_some() {
            put(&mut job, "  │ B", white);
            for (k, (_, col)) in chans.into_iter().enumerate() {
                put(&mut job, " ", col);
                put(&mut job, &self.compare.pix_b.filter(|_| pix.is_some()).map_or(dash.clone(), |b| fmt(b[k])), col);
            }
        }
        // H S V L: in the tooltip only (their width would move the bar)
        let hsvl = pix.map(|(c, _)| {
            let (r, g, b) = (c[0], c[1], c[2]);
            let mx = r.max(g).max(b);
            let mn = r.min(g).min(b);
            let d = mx - mn;
            let hue = if d <= 0.0 {
                0.0
            } else if mx == r {
                60.0 * (((g - b) / d).rem_euclid(6.0))
            } else if mx == g {
                60.0 * ((b - r) / d + 2.0)
            } else {
                60.0 * ((r - g) / d + 4.0)
            };
            let sat = if mx > 0.0 { d / mx } else { 0.0 };
            let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            format!("H {:>5.1}° S {:>5.3} V {:>7.4} L {:>7.4}", hue, sat, mx, lum)
        });
        // the counters: RAM, GPU (orange then red when short), channels, level / ms
        let ram = oom::ram_mb().map(|[avail, total, commit, _]| {
            let margin = oom::margin_mb(total);
            let low = avail.min(commit);
            let col = if low < margin {
                egui::Color32::from_rgb(255, 90, 80)
            } else if low < margin * 2 {
                egui::Color32::from_rgb(255, 170, 60)
            } else {
                grey
            };
            let gb = |mb: u64| format!("{:.0}", mb as f32 / 1024.0);
            let txt = format!("RAM {}/{} {}", gb(total.saturating_sub(avail)), gb(total), t("GB"));
            // its room: the used part as wide as the total
            let room = mono_w(&format!("RAM {}/{} {}", gb(total), gb(total), t("GB")));
            (txt, col, room)
        });
        let gpu = self.gpu.use_snapshot().filter(|s| s.total > 0).map(|s| {
            let share = s.share_used();
            let col = if share >= gpu_use::FULL_SHARE {
                egui::Color32::from_rgb(255, 90, 80)
            } else if share >= gpu_use::CLEAR_SHARE {
                egui::Color32::from_rgb(255, 170, 60)
            } else {
                grey
            };
            let gb = |b: u64| format!("{:.0}", b as f64 / (1u64 << 30) as f64);
            let txt = format!("GPU {}/{} {}", gb(s.used), gb(s.total), t("GB"));
            let room = mono_w(&format!("GPU {}/{} {}", gb(s.total), gb(s.total), t("GB")));
            (txt, col, room)
        });
        let chans_txt = fill(t("channels: {} · {} layer(s)"), &[&self.layer, &layers]);
        let chans_w = mono_w(&chans_txt);
        // the ms padded to 3 (mono): "level 2 ·   4 ms" and "level 2 ·  12 ms" stay in place
        let level_txt = fill(t("level {} · {} ms"), &[&self.last_level, &format!("{:>3.0}", self.frame_ms.min(999.0))]);
        let level_w = mono_w(&fill(t("level {} · {} ms"), &[&"8", &"999"])).max(mono_w(&level_txt));
        let full_text = {
            let mut s = vec![level_txt.clone()];
            s.extend(ram.as_ref().map(|r| r.0.clone()));
            s.extend(gpu.as_ref().map(|g| g.0.clone()));
            s.push(chans_txt.clone());
            s.push(job.text.clone());
            s.extend(hsvl);
            s.join("   ")
        };
        // the pixel block, on the right edge
        let galley = ui.painter().layout_job(job);
        let size = galley.size();
        let at_pos = egui::pos2(bar.max.x - size.x - 10.0, bar.center().y - size.y * 0.5);
        let painter = ui.painter_at(band);
        painter.rect_filled(band, 0.0, pal.surface);
        painter.galley(at_pos, galley, white);
        // viewer inputs (1-4) on the left of the bar
        let mut inputs_used = 0.0;
        if self.prefs.viewer_inputs_at != 1 {
            let left = egui::Rect::from_min_max(bar.min + egui::vec2(6.0, 0.0), egui::pos2((at_pos.x - 12.0).max(bar.min.x + 6.0), bar.max.y));
            let mut child = ui.new_child(egui::UiBuilder::new().max_rect(left).layout(egui::Layout::left_to_right(egui::Align::Center)));
            child.set_clip_rect(left);
            child.spacing_mut().item_spacing.x = 4.0;
            child.spacing_mut().button_padding = egui::vec2(7.0, 2.0);
            self.viewer_inputs(&mut child, false);
            inputs_used = child.min_rect().width();
        }
        // playback (Gear step 5): at a fixed place after the inputs
        let mut mid_left = bar.min.x + inputs_used + 12.0;
        if let Some(range) = self.tl_range {
            let tid = ui.id().with("info_transport_w");
            let tw: f32 = ui.data(|d| d.get_temp(tid)).unwrap_or(260.0);
            let l = bar.min.x + inputs_used + 12.0;
            if at_pos.x - 12.0 - l >= tw {
                let tr = egui::Rect::from_min_max(egui::pos2(l, bar.min.y), egui::pos2(l + tw + 40.0, bar.max.y));
                let mut c = ui.new_child(egui::UiBuilder::new().max_rect(tr).layout(egui::Layout::left_to_right(egui::Align::Center)));
                c.spacing_mut().item_spacing.x = 2.0;
                let cur = self.tl_pending.unwrap_or(self.engine.graph.frame);
                let io = self.engine.graph.in_out;
                self.timeline.units = self.prefs.tl_units;
                if let Some(f) = self.timeline.transport(&mut c, cur, range, &io, self.engine.graph.fps) {
                    self.goto_frame(f);
                }
                if self.timeline.units != self.prefs.tl_units {
                    self.prefs.tl_units = self.timeline.units;
                    self.prefs.save();
                }
                let used = c.min_rect().width();
                ui.data_mut(|d| d.insert_temp(tid, used));
                mid_left = l + used + 8.0;
            }
        }
        // in between, from the left: Region / proxy / playback, the zoom pill (with level / ms),
        // RAM, GPU, channels; their widths last frame (zoom pill, Playback group open and folded)
        let ctrl_id = ui.id().with("info_ctrl_w");
        let core_w: f32 = ui.data(|d| d.get_temp(ctrl_id)).unwrap_or(150.0);
        let lid = egui::Id::new("info_playback_group");
        let open_w: f32 = ui.data(|d| d.get_temp(lid.with(true))).unwrap_or(300.0);
        let fold_w: f32 = ui.data(|d| d.get_temp(lid.with(false))).unwrap_or(100.0);
        // 0: folded only when the room runs out; 1: opened by a click; 2: folded by a click
        let lecture_mode: u8 = ui.data(|d| d.get_temp(lid.with("mode"))).unwrap_or(0);
        let gap = 10.0;
        let room = at_pos.x - 12.0 - mid_left;
        let (mut show_chans, mut show_gpu, mut show_ram, mut show_level) = (true, gpu.is_some(), ram.is_some(), true);
        let need = |c: bool, g: bool, r: bool, l: bool, open: bool| -> f32 {
            core_w
                + if open { open_w } else { fold_w }
                + if l { level_w + 6.0 } else { 0.0 }
                + if r { ram.as_ref().map_or(0.0, |x| x.2) + gap } else { 0.0 }
                + if g { gpu.as_ref().map_or(0.0, |x| x.2) + gap } else { 0.0 }
                + if c { chans_w + gap } else { 0.0 }
        };
        // in order: channels, GPU, RAM, the Playback group folded (unless opened by a click), then
        // level / ms (the board's width: folded Playback, level / ms kept)
        let mut lecture_open = lecture_mode != 2;
        for k in 0..5 {
            if need(show_chans, show_gpu, show_ram, show_level, lecture_open) <= room {
                break;
            }
            match k {
                0 => show_chans = false,
                1 => show_gpu = false,
                2 => show_ram = false,
                3 => lecture_open = lecture_mode == 1,
                _ => show_level = false,
            }
        }
        let ctrl = egui::Rect::from_min_max(egui::pos2(mid_left, bar.min.y), egui::pos2(at_pos.x - 12.0, bar.max.y));
        let mut c = ui.new_child(egui::UiBuilder::new().max_rect(ctrl).layout(egui::Layout::right_to_left(egui::Align::Center)));
        c.set_clip_rect(ctrl);
        c.spacing_mut().item_spacing.x = gap;
        c.spacing_mut().interact_size.y = 20.0;
        c.spacing_mut().button_padding = egui::vec2(6.0, 1.0);
        for (s, f) in c.style_mut().text_styles.iter_mut() {
            if matches!(s, egui::TextStyle::Body | egui::TextStyle::Button | egui::TextStyle::Monospace) {
                f.size = 11.0;
            }
        }
        // a value right-aligned in its fixed room
        let fixed = |ui: &mut egui::Ui, text: &str, col: egui::Color32, w: f32| {
            let (r, _) = ui.allocate_exact_size(egui::vec2(w, 16.0), egui::Sense::hover());
            ui.painter().text(egui::pos2(r.right(), r.center().y), egui::Align2::RIGHT_CENTER, text, font.clone(), col);
        };
        if show_chans {
            fixed(&mut c, &chans_txt, grey, chans_w);
        }
        if let (true, Some((txt, col, w))) = (show_gpu, &gpu) {
            fixed(&mut c, txt, *col, *w);
        }
        if let (true, Some((txt, col, w))) = (show_ram, &ram) {
            fixed(&mut c, txt, *col, *w);
        }
        let core_used = self.info_controls(&mut c, show_level.then_some((level_txt.as_str(), level_w)), lecture_open);
        ui.data_mut(|d| d.insert_temp(ctrl_id, core_used));
        // right-click on the values: unit
        let r = ui.interact(egui::Rect::from_min_size(at_pos, size), ui.id().with("info_bar"), egui::Sense::click());
        let r = r.on_hover_text(full_text.trim());
        r.context_menu(|ui| {
            for (k, name) in [(0u8, "decimal values"), (1, "8-bit values (0-255)"), (2, "stops from 18 % grey (log2)")] {
                if ui.selectable_label(mode == k, t(name)).clicked() {
                    self.prefs.viewer_info_mode = k;
                    self.prefs.save();
                    ui.close();
                }
            }
        });
    }

    fn viewer_area(&mut self, ui: &mut egui::Ui) {
        // file loaded during this frame: loading screen on the next one, no decoding here
        self.preload_new_sources();
        if self.opening.is_some() {
            // the main window shows its loading card (a capture of itself behind it); a viewer
            // in its own window has none: it keeps the last image instead of going black until
            // the layers are decoded (a node shown for the first time caches them)
            if let (Some(r), Some((table, params)), true) = (self.last_viewer_rect, self.last_shown.clone(), self.graph_ui.viewed.is_some()) {
                ui.painter().add(egui_wgpu::Callback::new_paint_callback(r, ViewerCallback { params, table, table_b: None, lut_upload: None, scope: None, pools: (self.engine.pool_generation, self.engine.pool_buffers().to_vec()), slot: 0 }));
            }
            ui.ctx().request_repaint();
            return;
        }
        let ctx = ui.ctx().clone();
        let ctx = &ctx;
        let full_rect = ui.available_rect_before_wrap();
        // (the timeline is a card of its own, Tab::Timeline)
        let rect = full_rect;
        // the pixel aspect shown this frame (anamorphic images stretched, Ctrl+Shift+P: square)
        let par = self.update_view_par();
        // info bar: full-width strip under the image (the image stops above it; ] hides it)
        let (rect, info_rect) = if self.info_shown() {
            let r = egui::Rect::from_min_max(rect.min, egui::pos2(rect.max.x, rect.max.y - INFO_BAR_H));
            (r, Some(egui::Rect::from_min_max(egui::pos2(rect.min.x, r.max.y), rect.max)))
        } else {
            (rect, None)
        };
        self.viewer_rect = Some(rect);
        let ppp = ctx.pixels_per_point();
        let full_resp = ui.allocate_rect(rect, egui::Sense::click_and_drag());
        // region mode: the left button draws the region, the viewer's other tools do not get it
        // (the middle button still pans, the wheel still zooms)
        let resp = if self.region.on && !ctx.input(|i| i.pointer.middle_down()) { ui.interact(rect, ui.id().with("viewer_region_mode"), egui::Sense::hover()) } else { full_resp.clone() };
        // compare versions: asked from a Read's menu (or the test hook)
        let cmp_req = self.graph_ui.compare_request.take();
        // C over the viewer: wipe against the previous version, on / off
        let c_key = resp.hovered()
            && self.view3d.is_none()
            && !crate::graph_ui::text_field_focused(ctx)
            && ctx.input(|i| keys::pressed(i, Act::Compare));
        // ; and ' over the viewer: the previous / next view of the scene
        if let Some(c) = stereo_ui::handle_view_keys(ctx, &self.engine, resp.hovered()) {
            stereo_ui::apply(c, &mut self.engine);
        }
        let cmp_msg = match cmp_req {
            Some((id, pick)) => self.compare.start(&mut self.engine, id, pick),
            None if c_key => self.compare.toggle(&mut self.engine, self.graph_ui.selected),
            None => self.compare.test_hook(ctx, &mut self.engine, self.graph_ui.selected),
        };
        if let Some(m) = cmp_msg {
            self.message = m;
            self.msg_at = ctx.input(|i| i.time);
            self.graph_ui.viewed = self.engine.graph.viewed();
        }
        // matte overlay, bars, overlays, A / B swap, settings, input process, pixel aspect (viewer2d.rs)
        self.handle_viewer2d_keys(ctx, resp.hovered());

        // F, or middle click without dragging: fit the image to the screen
        // (the keys only while no text field has the focus: typing an F in a field over the viewer
        // must not refit the image)
        let typing = graph_ui::text_field_focused(ctx);
        let fit_key = resp.hovered() && ctx.input(|i| (!typing && keys::pressed(i, Act::FitImage)) || i.pointer.button_clicked(egui::PointerButton::Middle));
        let has_image = self.graph_ui.viewed.is_some() && self.viewed_size().0 > 1;
        // (the zoom locked, Alt+Z: the new image keeps it)
        if has_image && !self.had_image && !self.viewer_zoom.lock {
            self.fit_pending = true;
        }
        self.had_image = has_image;
        if self.fit_pending || fit_key {
            self.fit(rect, ppp);
            self.fit_pending = false;
            // GEAR_COMP_ZOOM=<image pixels per screen pixel>: zoom forced at startup (tests)
            if let Some(z) = std::env::var("GEAR_COMP_ZOOM").ok().and_then(|v| v.parse::<f32>().ok()) {
                self.scale = z;
            }
        }
        // P: pause (the image stays while the scene changes), U: updated once (viewers.rs)
        let mask_selected = matches!(self.graph_ui.selected.and_then(|s| self.engine.graph.get(s)).map(|n| &n.kind), Some(NodeKind::Mask(_)));
        self.pause_keys(ctx, resp.hovered(), mask_selected);
        let paused = self.viewers.paused && self.viewers.update_once == 0 && self.last_shown.is_some();
        // A (mouse over the viewer): alpha, and back to rgb when pressed again
        if resp.hovered()
            && !graph_ui::text_field_focused(ctx)
            && ctx.input(|i| keys::pressed(i, Act::AlphaChannel))
        {
            self.channel = if self.channel == 4 { 0 } else { 4 };
        }
        // Ctrl+P: proxy on / off
        if self.prefs.proxy_enabled && !graph_ui::text_field_focused(ctx) && ctx.input(|i| keys::pressed(i, Act::Proxy)) {
            if self.proxy == 0 {
                self.proxy = self.proxy_last.max(1);
            } else {
                self.proxy_last = self.proxy;
                self.proxy = 0;
            }
        }
        // H, or middle double-click: 100 % (1:1) around the cursor
        if resp.hovered() && ctx.input(|i| (!typing && keys::pressed(i, Act::ImageOneToOne)) || i.pointer.button_double_clicked(egui::PointerButton::Middle)) {
            let c = resp.hover_pos().unwrap_or(rect.center());
            let sx = (c.x - rect.min.x) * ppp;
            let sy = (c.y - rect.min.y) * ppp;
            let ix = self.view_x + sx * self.scale;
            let iy = self.view_y + sy * self.scale;
            self.scale = 1.0;
            self.view_x = ix - sx;
            self.view_y = iy - sy;
        }
        // Shift+H fill, Alt+Z zoom lock, Alt / Ctrl + digit set zoom (bookmarks.rs)
        let zoom_hover = resp.hovered().then(|| resp.hover_pos()).flatten();
        self.handle_viewer_zoom_keys(ctx, zoom_hover, rect, ppp, typing);
        // Ramp_P: Ctrl+click = start, Ctrl+Shift+click = end (3D position under the cursor); button
        // held, the point follows the mouse
        let rp_pick = resp.clicked() || (resp.dragged_by(egui::PointerButton::Primary) && resp.drag_delta() != egui::Vec2::ZERO);
        // A picker armed in a node's panel belongs to that node: another node selected switches
        // it off. Left armed, it took every Ctrl+click in the image, so a Cryptomatte selected
        // afterwards sampled a colour instead of picking its objects.
        if pipette_get(ctx) == 0 {
            self.pipette_owner = None;
        } else {
            match self.pipette_owner {
                None => self.pipette_owner = Some(self.graph_ui.selected),
                Some(owner) if owner != self.graph_ui.selected => {
                    pipette_set(ctx, 0);
                    self.pipette_owner = None;
                    self.pipette_drag = None;
                    self.pipette_last = None;
                }
                Some(_) => {}
            }
        }
        let pip_armed = pipette_get(ctx) != 0;
        if rp_pick && !pip_armed && ctx.input(|i| i.modifiers.command) {
            if let (Some(pos), Some(sel)) = (resp.interact_pointer_pos(), self.graph_ui.selected) {
                let layer = match self.engine.graph.get(sel).map(|n| &n.kind) {
                    Some(NodeKind::RampP(rp)) => Some(rp.layer.clone()),
                    _ => None,
                };
                if let Some(layer) = layer {
                    let ix = (self.view_x + (pos.x - rect.min.x) * ppp * self.scale) / par;
                    let iy = self.view_y + (pos.y - rect.min.y) * ppp * self.scale;
                    let end = ctx.input(|i| i.modifiers.shift);
                    let v = if ix >= 0.0 && iy >= 0.0 { self.engine.sample_layer(sel, &layer, ix as u32, iy as u32) } else { None };
                    match v {
                        Some(v) => {
                            if let Some(NodeKind::RampP(rp)) = self.engine.graph.get_mut(sel).map(|n| &mut n.kind) {
                                if end {
                                    rp.p1 = [v[0], v[1], v[2]];
                                    rp.pick1 = Some([ix, iy]);
                                } else {
                                    rp.p0 = [v[0], v[1], v[2]];
                                    rp.pick0 = Some([ix, iy]);
                                }
                            }
                            self.message = fill(t("Ramp_P: {} = {}, {}, {}"), &[&if end { t("end") } else { t("start") }, &format!("{:.3}", v[0]), &format!("{:.3}", v[1]), &format!("{:.3}", v[2])]);
                        }
                        None => self.message = fill(t("Ramp_P: no {} pass under the cursor"), &[&layer]),
                    }
                }
            }
        }
        // Relight: Ctrl+click on a surface, the light faces it (normal and position under the cursor)
        if rp_pick && !pip_armed && ctx.input(|i| i.modifiers.command) {
            if let (Some(pos), Some(sel)) = (resp.interact_pointer_pos(), self.graph_ui.selected) {
                if let Some(NodeKind::Relight(rl)) = self.engine.graph.get(sel).map(|n| &n.kind) {
                    let (nl, pl) = (rl.normal_layer.clone(), rl.position_layer.clone());
                    let ix = (self.view_x + (pos.x - rect.min.x) * ppp * self.scale) / par;
                    let iy = self.view_y + (pos.y - rect.min.y) * ppp * self.scale;
                    let at = |e: &adam_engine::Engine, l: &str| if ix >= 0.0 && iy >= 0.0 { e.sample_layer(sel, l, ix as u32, iy as u32) } else { None };
                    match (at(&self.engine, &nl), at(&self.engine, &pl)) {
                        (Some(n), p) if n[0] != 0.0 || n[1] != 0.0 || n[2] != 0.0 => {
                            let p = p.map_or([0.0; 3], |p| [p[0], p[1], p[2]]);
                            let seen = self.engine.relight_camera(sel);
                            if let Some(NodeKind::Relight(rl)) = self.engine.graph.get_mut(sel).map(|n| &mut n.kind) {
                                rl.face(p, [n[0], n[1], n[2]], seen.as_ref());
                                rl.pick = Some([ix, iy]);
                            }
                            self.graph_ui.acted = true;
                        }
                        _ => self.message = fill(t("Relight: no {} pass under the cursor"), &[&nl]),
                    }
                }
            }
        }
        // DataMask: Ctrl+click takes the pass value (P, N…) under the cursor as position;
        // button held, the position follows the mouse
        let dm_pick = resp.clicked() || (resp.dragged_by(egui::PointerButton::Primary) && resp.drag_delta() != egui::Vec2::ZERO);
        if dm_pick && !pip_armed && ctx.input(|i| i.modifiers.command) {
            if let (Some(pos), Some(sel)) = (resp.interact_pointer_pos(), self.graph_ui.selected) {
                let layer = match self.engine.graph.get(sel).map(|n| &n.kind) {
                    Some(NodeKind::DataMask(dm)) => Some(dm.layer.clone()),
                    _ => None,
                };
                if let Some(layer) = layer {
                    let ix = (self.view_x + (pos.x - rect.min.x) * ppp * self.scale) / par;
                    let iy = self.view_y + (pos.y - rect.min.y) * ppp * self.scale;
                    let v = if ix >= 0.0 && iy >= 0.0 { self.engine.sample_layer(sel, &layer, ix as u32, iy as u32) } else { None };
                    match v {
                        Some(v) => {
                            let end = ctx.input(|i| i.modifiers.shift);
                            // scene size around the point: pass difference at 60 px (for a usable
                            // default radius, the scene may be in cm, in m…)
                            let mut reach = 0.0f32;
                            for (dx, dy) in [(60i64, 0i64), (-60, 0), (0, 60), (0, -60)] {
                                let (qx, qy) = (ix as i64 + dx, iy as i64 + dy);
                                if qx >= 0 && qy >= 0 {
                                    if let Some(q) = self.engine.sample_layer(sel, &layer, qx as u32, qy as u32) {
                                        let d = ((q[0] - v[0]).powi(2) + (q[1] - v[1]).powi(2) + (q[2] - v[2]).powi(2)).sqrt();
                                        if d.is_finite() {
                                            reach = reach.max(d);
                                        }
                                    }
                                }
                            }
                            if let Some(NodeKind::DataMask(dm)) = self.engine.graph.get_mut(sel).map(|n| &mut n.kind) {
                                // first placement (radius still default): sphere of about 120 px
                                if dm.shape != adam_engine::DataShape::Gradient && dm.rmax == 1.0 && dm.rmin == 0.0 && reach > 0.0 {
                                    dm.rmax = (reach * 100.0).round() / 100.0;
                                    dm.rmin = (dm.rmax * 0.5 * 100.0).round() / 100.0;
                                }
                                if dm.shape == adam_engine::DataShape::Gradient && end {
                                    dm.end = [v[0], v[1], v[2]];
                                    dm.pick1 = Some([ix, iy]);
                                } else {
                                    dm.pos = [v[0], v[1], v[2]];
                                    dm.pick0 = Some([ix, iy]);
                                }
                            }
                            self.message = fill(t("DataMask: position = {}, {}, {} ({})"), &[&format!("{:.3}", v[0]), &format!("{:.3}", v[1]), &format!("{:.3}", v[2]), &layer]);
                        }
                        None => self.message = fill(t("DataMask: no {} pass under the cursor"), &[&layer]),
                    }
                }
            }
        }
        // Mask: magic wand (click: new selection, Shift+click:
        // add, Alt+click: remove)
        if resp.clicked() && !ctx.input(|i| i.modifiers.command) && self.mask_tool == 0 && !self.annot.on {
            if let (Some(sel), Some(p)) = (self.graph_ui.selected, resp.interact_pointer_pos()) {
                let ix = (self.view_x + (p.x - rect.min.x) * ppp * self.scale) / par;
                let iy = self.view_y + (p.y - rect.min.y) * ppp * self.scale;
                let (shift, alt) = ctx.input(|i| (i.modifiers.shift, i.modifiers.alt));
                if let Some(NodeKind::Mask(mp)) = self.engine.graph.get_mut(sel).map(|n| &mut n.kind) {
                    let mode = if alt {
                        2
                    } else if shift {
                        1
                    } else {
                        0
                    };
                    if mode == 0 {
                        mp.ops.clear();
                    }
                    mp.ops.push(adam_engine::WandOp { x: ix, y: iy, tolerance: mp.tolerance, contiguous: mp.contiguous, mode });
                    self.message = fill(t("Magic wand: {} click(s)"), &[&mp.ops.len()]);
                }
            }
        }
        // Bokeh: Ctrl+click = focus on the depth of the clicked point; Ctrl+drag
        // moves it over the image (the viewer does not pan meanwhile)
        // Grid (P pass): Ctrl+click = grid origin at the scene point under the cursor
        if rp_pick && !pip_armed && ctx.input(|i| i.modifiers.command) {
            if let (Some(pos), Some(sel)) = (resp.interact_pointer_pos(), self.graph_ui.selected) {
                let layer = match self.engine.graph.get(sel).map(|n| &n.kind) {
                    Some(NodeKind::Grid(gp)) if gp.source == 1 => Some(gp.layer.clone()),
                    _ => None,
                };
                if let Some(layer) = layer {
                    let ix = (self.view_x + (pos.x - rect.min.x) * ppp * self.scale) / par;
                    let iy = self.view_y + (pos.y - rect.min.y) * ppp * self.scale;
                    let v = if ix >= 0.0 && iy >= 0.0 { self.engine.sample_layer(sel, &layer, ix as u32, iy as u32) } else { None };
                    match v.filter(|v| v[..3] != [0.0; 3]) {
                        Some(v) => {
                            if let Some(NodeKind::Grid(gp)) = self.engine.graph.get_mut(sel).map(|n| &mut n.kind) {
                                gp.origin = [v[0], v[1], v[2]];
                                gp.pick = Some([ix, iy]);
                            }
                            self.message = fill(t("Grid: origin = {}, {}, {}"), &[&format!("{:.3}", v[0]), &format!("{:.3}", v[1]), &format!("{:.3}", v[2])]);
                        }
                        None => self.message = fill(t("Grid: no {} pass under the cursor"), &[&layer]),
                    }
                }
            }
        }
        let bokeh_focus = !pip_armed && ctx.input(|i| i.modifiers.command) && matches!(self.graph_ui.selected.and_then(|s| self.engine.graph.get(s)).map(|n| &n.kind), Some(NodeKind::Bokeh(_)));
        if bokeh_focus && (resp.clicked() || resp.dragged_by(egui::PointerButton::Primary)) {
            if let Some(sel) = self.graph_ui.selected {
                // a linked camera gives the focus: the click would change a setting the node does not use
                let from_camera = adam_engine::bokeh::camera_lens(&self.engine.graph, sel, self.engine.graph.frame)
                    .filter(|l| l.focus_distance.is_some() && matches!(self.engine.graph.get(sel).map(|n| &n.kind), Some(NodeKind::Bokeh(b)) if b.real_lens))
                    .map(|l| self.engine.graph.get(l.camera).map(|c| c.name.clone()).unwrap_or_default());
                if let Some(cam) = from_camera {
                    self.message = fill(t("Focus comes from {}: Ctrl+click does not change it."), &[&cam]);
                } else if let Some((NodeKind::Bokeh(bp), inputs)) = self.engine.graph.get(sel).map(|n| (n.kind.clone(), n.inputs.clone())) {
                    let dnode = inputs.get(1).copied().flatten().or(inputs.first().copied().flatten());
                    if let (Some(dn), Some(p)) = (dnode, resp.interact_pointer_pos()) {
                        let ix = (self.view_x + (p.x - rect.min.x) * ppp * self.scale) / par;
                        let iy = self.view_y + (p.y - rect.min.y) * ppp * self.scale;
                        match (ix >= 0.0 && iy >= 0.0).then(|| self.engine.sample_layer(dn, &bp.depth_layer, ix as u32, iy as u32)).flatten() {
                            Some(v) if v[0] > 0.0 => {
                                let z = if bp.depth_style == "inverse" { 1.0 / v[0] } else { v[0] };
                                if let Some(NodeKind::Bokeh(b)) = self.engine.graph.get_mut(sel).map(|n| &mut n.kind) {
                                    b.focal_plane = z;
                                }
                                self.message = fill(t("Focus: {} (pixel {}, {})"), &[&format!("{z:.3}"), &(ix as u32), &(iy as u32)]);
                            }
                            _ => self.message = t("Focus: no depth under the cursor").into(),
                        }
                    }
                }
            }
        }
        let crypto_sel = matches!(self.graph_ui.selected.and_then(|s| self.engine.graph.get(s)).map(|n| &n.kind), Some(NodeKind::Cryptomatte { .. }));
        if !crypto_sel {
            self.crypto_pick = false;
        }
        // Pick switched on for a Cryptomatte the viewer does not show: shown, so that what is
        // picked shows (picking into a node out of the viewer looked like nothing happened)
        if std::mem::take(&mut self.crypto_pick_show) && crypto_sel && self.graph_ui.viewed != self.graph_ui.selected {
            self.engine.graph.set_viewed(self.graph_ui.selected);
            self.graph_ui.viewed = self.graph_ui.selected;
        }
        let pick_click = ctx.input(|i| i.modifiers.command) || (self.crypto_pick && crypto_sel && !self.brush.on);
        // picked when the button goes down, where it went down (an eyedropper): a click whose
        // mouse moves a few pixels before the release is a drag for egui, and picked nothing
        let pick_press = resp.hovered() && ctx.input(|i| i.pointer.primary_pressed());
        if pick_press && !pip_armed && pick_click && matches!(self.graph_ui.selected.and_then(|s| self.engine.graph.get(s)).map(|n| &n.kind), Some(NodeKind::Cryptomatte { .. }) | Some(NodeKind::Decal(_)) | Some(NodeKind::Texture(_))) {
            if let (Some(pos), Some(sel)) = (ctx.input(|i| i.pointer.press_origin()), self.graph_ui.selected) {
                let ix = (self.view_x + (pos.x - rect.min.x) * ppp * self.scale) / par;
                let iy = self.view_y + (pos.y - rect.min.y) * ppp * self.scale;
                if ix >= 0.0 && iy >= 0.0 {
                    match self.engine.crypto_pick(sel, ix as u32, iy as u32) {
                        Some(name) => {
                            if let Some(NodeKind::Texture(tp)) = self.engine.graph.get_mut(sel).map(|n| &mut n.kind) {
                                if let Some(k) = tp.selection.iter().position(|s| *s == name) {
                                    tp.selection.remove(k);
                                    self.message = fill(t("Eyedropper: removed {}"), &[&name]);
                                } else {
                                    tp.selection.push(name.clone());
                                    self.message = fill(t("Eyedropper: added {}"), &[&name]);
                                }
                            }
                            if let Some(NodeKind::Decal(dp)) = self.engine.graph.get_mut(sel).map(|n| &mut n.kind) {
                                if let Some(k) = dp.selection.iter().position(|s| *s == name) {
                                    dp.selection.remove(k);
                                    self.message = fill(t("Eyedropper: removed {}"), &[&name]);
                                } else {
                                    dp.selection.push(name.clone());
                                    self.message = fill(t("Eyedropper: added {}"), &[&name]);
                                }
                                dp.fitted = false;
                            }
                            if let Some(NodeKind::Cryptomatte { selection, .. }) = self.engine.graph.get_mut(sel).map(|n| &mut n.kind) {
                                // the object matched by a wildcard: "-name" removes it; "-name" already there: restored
                                let entry = [(name.clone(), 0u32)];
                                let on = !adam_engine::crypto_select(&entry, selection).is_empty();
                                let minus = format!("-{name}");
                                if let Some(k) = selection.iter().position(|s| *s == name) {
                                    selection.remove(k);
                                    if !adam_engine::crypto_select(&entry, selection).is_empty() {
                                        selection.push(minus);
                                    }
                                    self.message = fill(t("Eyedropper: removed {}"), &[&name]);
                                } else if on {
                                    selection.push(minus);
                                    self.message = fill(t("Eyedropper: removed {}"), &[&name]);
                                } else {
                                    selection.retain(|s| *s != minus);
                                    if adam_engine::crypto_select(&entry, selection).is_empty() {
                                        selection.push(name.clone());
                                    }
                                    self.message = fill(t("Eyedropper: added {}"), &[&name]);
                                }
                            }
                        }
                        None => self.message = t("Eyedropper: nothing under the cursor (or the selected node is not a Cryptomatte)").into(),
                    }
                    // picked into a node the viewer does not show (Ctrl+click): said, else the
                    // pick seems to do nothing
                    if self.graph_ui.viewed != Some(sel) {
                        let name = self.engine.graph.get(sel).map(|n| n.name.clone()).unwrap_or_default();
                        self.message = format!("{} — {}", self.message, fill(t("{} is not in the viewer: press 1 to see it"), &[&name]));
                    }
                }
            }
        }
        // armed color picker (💧): Ctrl + click takes the color; Ctrl held while
        // dragging, the color follows the mouse; Ctrl + Shift + drag: area average. It
        // stays armed until Esc or a new click on 💧; without Ctrl, the viewer works as
        // usual.
        let pip = pipette_get(ctx);
        if pip != 0 {
            let (ctrl, shift, down) = ctx.input(|i| (i.modifiers.command, i.modifiers.shift, i.pointer.primary_down()));
            if ctrl {
                ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
            }
            let to_px = |p: egui::Pos2| ((self.view_x + (p.x - rect.min.x) * ppp * self.scale) / par, self.view_y + (p.y - rect.min.y) * ppp * self.scale);
            let pos = ctx.input(|i| i.pointer.latest_pos()).filter(|p| rect.contains(*p));
            if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                pipette_set(ctx, 0);
                self.pipette_drag = None;
                self.pipette_last = None;
                self.message = t("Eyedropper cancelled").into();
            } else if self.pipette_drag.is_some() && resp.drag_stopped() {
                if let (Some(a), Some(b)) = (self.pipette_drag.take(), ctx.input(|i| i.pointer.latest_pos())) {
                    let ((ax, ay), (bx, by)) = (to_px(a), to_px(b));
                    let r = [ax.min(bx).max(0.0) as u32, ay.min(by).max(0.0) as u32, ax.max(bx).max(0.0) as u32, ay.max(by).max(0.0) as u32];
                    self.pipette_pick = Some((pip, r));
                }
            } else if ctrl && shift && resp.drag_started_by(egui::PointerButton::Primary) {
                // a dragged rectangle: the area average
                self.pipette_drag = resp.interact_pointer_pos();
            } else if ctrl && self.pipette_drag.is_none() && ((down && resp.is_pointer_button_down_on()) || resp.clicked()) {
                // the pixel under the mouse, re-sampled on each move while the button is held
                if let Some(p) = pos.filter(|p| self.pipette_last != Some(*p)) {
                    let (ix, iy) = to_px(p);
                    if ix >= 0.0 && iy >= 0.0 {
                        self.pipette_pick = Some((pip, [ix as u32, iy as u32, ix as u32, iy as u32]));
                    }
                    self.pipette_last = Some(p);
                }
            }
            if !down {
                self.pipette_last = None;
            }
            if let (Some(a), Some(b)) = (self.pipette_drag, ctx.input(|i| i.pointer.latest_pos())) {
                let r = egui::Rect::from_two_pos(a, b);
                ui.painter().rect_stroke(r, 0.0, egui::Stroke::new(1.0, egui::Color32::WHITE), egui::StrokeKind::Middle);
                ui.painter().rect_stroke(r.expand(1.0), 0.0, egui::Stroke::new(1.0, egui::Color32::BLACK), egui::StrokeKind::Middle);
            }
        }
        // region colour picker: Ctrl+Shift+drag (no picker armed), Ctrl+right click clears it
        {
            let (vx0, vy0, sc) = (self.view_x, self.view_y, self.scale);
            let to_img = |p: egui::Pos2| [(vx0 + (p.x - rect.min.x) * ppp * sc) / par, vy0 + (p.y - rect.min.y) * ppp * sc];
            self.sample_input(ctx, &resp, &to_img);
        }
        // 1 = Cryptomatte mask, 2 = RotoPaint, 3 = Roto (shapes)
        let paint_kind = self.graph_ui.selected.and_then(|s| self.engine.graph.get(s)).map(|n| match n.kind {
            NodeKind::Cryptomatte { .. } => 1,
            NodeKind::RotoPaint { .. } => 2,
            NodeKind::Roto { .. } => 3,
            NodeKind::Ramp(_) => 4,
            NodeKind::Flare(_) => 5,
            NodeKind::Transform(_) => 6,
            NodeKind::Crop(ref cp) if !cp.reformat => 7,
            NodeKind::CropFactor(_) => 8,
            NodeKind::Mask(_) => 9,
            NodeKind::RampP(_) => 10,
            NodeKind::DataMask(ref dm) if dm.shape == adam_engine::DataShape::Gradient => 10,
            NodeKind::GridWarp(_) => 11,
            NodeKind::Tracker(_) => 12,
            NodeKind::CornerPin(_) => 13,
            NodeKind::PlanarTracker(_) => 14,
            NodeKind::CameraTracker(_) => 17,
            NodeKind::Measure(_) => 18,
            NodeKind::ColorOp(ref cp) if cp.op == adam_engine::ColorOp::Vignette => 15,
            NodeKind::Matte(_) => 16,
            _ => 0,
        });
        let paint_kind = paint_kind.unwrap_or(0);
        // during picking, the click neither paints nor edits anything
        // nor during annotation
        let annot = self.annot.on;
        // (Q over the viewer: no handle shown nor used)
        let paint_kind = if pip != 0 || annot || self.v2d.overlays_off { 0 } else { paint_kind };
        // Tab over the viewer (not while typing): 3D view on / off
        let typing = ctx.memory(|m| m.focused()).is_some_and(|f| egui::text_edit::TextEditState::load(ctx, f).is_some());
        if resp.hovered() && !typing && ctx.input(|i| keys::pressed(i, Act::View3dToggle)) {
            match self.view3d.take() {
                Some(v) => self.view3d_keep = v,
                None => self.view3d = Some(std::mem::take(&mut self.view3d_keep)),
            }
            if let Some(f) = ctx.memory(|m| m.focused()) {
                ctx.memory_mut(|m| m.surrender_focus(f));
            }
        }
        // GEAR_COMP_TEST_ORBIT: 3D view on 10 s after start, turning 2 degrees per frame, 300 frames
        if std::env::var_os("GEAR_COMP_TEST_ORBIT").is_some() && ctx.input(|i| i.time) > 10.0 {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let v = self.view3d.get_or_insert_with(Default::default);
            v.yaw += 2.0;
            trace(&format!("orbit {n}"));
            if n >= 300 {
                std::process::exit(0);
            }
            ctx.request_repaint();
        }
        let v3 = self.view3d.is_some();
        let paint_kind = if v3 { 0 } else { paint_kind };
        let painting = self.brush.on && (paint_kind == 1 || paint_kind == 2 || (paint_kind == 9 && self.mask_tool == 2) || paint_kind == 16);
        let roto_active = (3..=8).contains(&paint_kind) || (paint_kind == 9 && (self.mask_tool == 1 || (3..=5).contains(&self.mask_tool))) || paint_kind == 10 || paint_kind == 11 || paint_kind == 12 || paint_kind == 13 || paint_kind == 14 || paint_kind == 15 || paint_kind == 16 || paint_kind == 17 || paint_kind == 18;
        let to_image = |p: egui::Pos2| -> [f32; 2] {
            [(self.view_x + (p.x - rect.min.x) * ppp * self.scale) / par, self.view_y + (p.y - rect.min.y) * ppp * self.scale]
        };
        let alt = ctx.input(|i| i.modifiers.alt);
        // clone: Ctrl + held left click freezes the source where it is
        // (brush + offset), only the target (the brush) moves; on click release, the offset is
        // fixed and both move together (even with Ctrl still held); a new Ctrl + click
        // re-freezes the source
        let cloning = painting && paint_kind == 2 && self.brush.tool == PaintTool::Clone && pipette_get(ctx) == 0;
        let ctrl = ctx.input(|i| i.modifiers.command);
        let press = ctx.input(|i| i.pointer.primary_pressed().then(|| i.pointer.interact_pos()).flatten()).filter(|p| rect.contains(*p));
        // Alt + click (held: follows the mouse) while painting: the brush's colour picked from
        // the image
        if painting && alt && !ctrl && resp.hovered() {
            ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
            if ctx.input(|i| i.pointer.primary_down()) {
                if let Some(p) = ctx.input(|i| i.pointer.latest_pos()).filter(|p| rect.contains(*p)) {
                    let [ix, iy] = to_image(p);
                    if ix >= 0.0 && iy >= 0.0 {
                        self.pipette_pick = Some((PIP_PAINT, [ix as u32, iy as u32, ix as u32, iy as u32]));
                    }
                }
            }
        }
        if cloning && ctrl && self.brush.clone_hold.is_none() {
            if let Some(p) = press {
                let cur = to_image(p);
                let o = self.brush.clone_off.unwrap_or([0.0, 0.0]);
                self.brush.clone_hold = Some([cur[0] + o[0], cur[1] + o[1]]);
                self.message = t("Clone: source frozen — move to the target, release to set").into();
            }
        }
        if let Some(src) = self.brush.clone_hold {
            if !ctx.input(|i| i.pointer.primary_down()) {
                if let Some(h) = ctx.input(|i| i.pointer.hover_pos()) {
                    let ip = to_image(h);
                    self.brush.clone_off = Some([src[0] - ip[0], src[1] - ip[1]]);
                    self.message = fill(t("Clone: offset {}, {}"), &[&format!("{:.0}", src[0] - ip[0]), &format!("{:.0}", src[1] - ip[1])]);
                }
                self.brush.clone_hold = None;
            }
        }
        // the clone's onion skin: its jack, in the middle of the viewer, moves the source
        let jack_held = cloning
            && self.brush.extras.onion
            && paint_tools::clone_jack(ctx, &resp, &ui.painter_at(rect), rect, &mut self.brush.extras, &mut self.brush.clone_off, ppp * self.scale);
        if painting && !ctrl && !alt && self.brush.clone_hold.is_none() && !jack_held {
            if let Some(p) = resp.interact_pointer_pos() {
                let ip = to_image(p);
                let radius = self.brush.size * 0.5;
                let new_stroke = resp.drag_started_by(egui::PointerButton::Primary) || resp.clicked();
                let dragging = resp.dragged_by(egui::PointerButton::Primary);
                let shift_line = new_stroke && ctx.input(|i| i.modifiers.shift) && self.brush.last_point.is_some();
                let frame = self.engine.graph.frame;
                let kind = self.graph_ui.selected.and_then(|s| self.engine.graph.get_mut(s)).map(|n| &mut n.kind);
                if new_stroke {
                    let points = if shift_line { vec![self.brush.last_point.unwrap(), ip] } else { vec![ip] };
                    let st = adam_engine::Stroke {
                        add: self.brush.add,
                        radius,
                        hardness: self.brush.hardness,
                        opacity: self.brush.opacity,
                        flow: self.brush.flow,
                        spacing: 0.25,
                        points,
                    };
                    self.brush.stroking = false;
                    match kind {
                        Some(NodeKind::Cryptomatte { strokes, .. }) => {
                            strokes.push(st);
                            self.brush.stroking = true;
                        }
                        Some(NodeKind::Mask(mp)) => {
                            mp.strokes.push(st);
                            self.brush.stroking = true;
                        }
                        Some(NodeKind::Matte(mp)) => {
                            mp.paint.entry(frame).or_default().push(adam_engine::MatteStroke { refine: self.matte.refine_brush, stroke: st });
                            self.brush.stroking = true;
                        }
                        Some(NodeKind::RotoPaint { strokes }) => {
                            let offset = match (self.brush.tool, self.brush.clone_off, self.brush.clone_src) {
                                (PaintTool::Clone, Some(o), _) => Some(o),
                                (PaintTool::Clone, None, _) => None,
                                _ => Some([0.0, 0.0]),
                            };
                            match offset {
                                Some(offset) => {
                                    let c = self.brush.color;
                                    strokes.push(adam_engine::PaintStroke {
                                        tool: self.brush.tool,
                                        stroke: st,
                                        color: [c[0], c[1], c[2], 1.0],
                                        offset,
                                        lifetime: self.brush.stroke_lifetime(frame),
                                        effect: paint_tools::effect_for(self.brush.tool, &self.brush.extras),
                                    });
                                    self.brush.stroking = true;
                                }
                                None => self.message = t("Clone: Ctrl + drag from the source to where you paint").into(),
                            }
                        }
                        _ => {}
                    }
                    self.brush.last_point = Some(ip);
                } else if dragging && self.brush.stroking {
                    self.brush.last_point = Some(ip);
                    let pts = match kind {
                        Some(NodeKind::Cryptomatte { strokes, .. }) => strokes.last_mut().map(|s| &mut s.points),
                        Some(NodeKind::Mask(mp)) => mp.strokes.last_mut().map(|s| &mut s.points),
                        Some(NodeKind::Matte(mp)) => mp.paint.get_mut(&frame).and_then(|v| v.last_mut()).map(|s| &mut s.stroke.points),
                        Some(NodeKind::RotoPaint { strokes }) => strokes.last_mut().map(|s| &mut s.stroke.points),
                        _ => None,
                    };
                    if let Some(pts) = pts {
                        extend_stroke(pts, ip, radius);
                    }
                }
            }
        }
        // Alt+right-drag: horizontal = size, vertical = hardness
        if painting && resp.dragged_by(egui::PointerButton::Secondary) && ctx.input(|i| i.modifiers.alt) {
            let d = resp.drag_delta() * ppp;
            self.brush.size = (self.brush.size + d.x * 2.0 * self.scale).clamp(1.0, 5000.0);
            // down = harder, up = softer
            self.brush.hardness = (self.brush.hardness + d.y * 0.004).clamp(0.0, 1.0);
            if !self.brush.resizing {
                // the preview stays where the gesture started
                self.brush.preview_at = resp.interact_pointer_pos();
            }
            self.brush.resizing = true;
        } else {
            if self.brush.resizing {
                self.brush.preview_at = None;
            }
            self.brush.resizing = false;
        }
        // Ctrl + drag (left button) is used by nodes that pick a point in the image (DataMask,
        // Ramp_P, Bokeh…): the image does not move, otherwise the point under the mouse would stay the same
        let ctrl_pick = ctx.input(|i| i.modifiers.command);
        let pan_drag = if painting || roto_active || annot {
            resp.dragged_by(egui::PointerButton::Middle)
        } else if bokeh_focus || ctrl_pick {
            resp.dragged() && !resp.dragged_by(egui::PointerButton::Primary)
        } else {
            resp.dragged()
        };
        if v3 {
            // what F frames, gathered only when it is pressed
            let pts = if resp.hovered() && ctx.input(|i| keys::pressed(i, Act::Frame3d)) {
                crate::geo3d_ui::scene_for_view(&self.engine.graph, self.graph_ui.viewed).map(|s| self.engine.scene_frame_points(s)).unwrap_or_default()
            } else {
                Vec::new()
            };
            let size = (((rect.width() * ppp).round() as u32).max(1), ((rect.height() * ppp).round() as u32).max(1));
            let scene = crate::geo3d_ui::scene_for_view(&self.engine.graph, self.graph_ui.viewed);
            let mut handle_busy = false;
            let mut cam_move = None;
            if let Some(v) = self.view3d.as_mut() {
                // keys of the 3D view: orthographic views, handles, soft selection, lock, settings
                if resp.hovered() && !typing {
                    if let Some(m) = crate::view3d_tools::handle_view3d_keys(ctx, v, &self.engine.graph) {
                        self.message = m;
                    }
                }
                // N held + left drag: the soft selection's radius (the view does not move)
                let n_drag = (resp.hovered() || resp.dragged()) && crate::view3d_tools::soft_radius_drag(ctx, &resp, v);
                // the handles of the selected object take the drags that start on them
                let project = self.engine.graph.project_size(&self.engine.sources);
                let (cam, _) = v.view_cam(&self.engine.graph, size, project);
                if let (false, Some(scr)) = (n_drag, crate::view3d_tools::Screen::new(cam, size, rect, ppp)) {
                    handle_busy = crate::view3d_tools::handles_input(ctx, &resp, v, &mut self.engine.graph, &self.engine.sources, scene, self.graph_ui.selected, &scr);
                } else {
                    v.drag = None;
                }
                cam_move = v.input(ctx, &resp, &pts, &self.engine.graph, !handle_busy && !n_drag).zip(v.through);
                handle_busy |= n_drag;
            }
            // locked to the camera looked through (Ctrl+L): the view's move moves that camera
            if let Some((world, id)) = cam_move {
                if let Err(e) = crate::view3d_tools::set_camera_world(&mut self.engine.graph, id, &world) {
                    self.message = t(e).to_string();
                }
            }
            // S: selection on / off (Esc: off); then a click picks the node under the mouse,
            // and a mesh's prim is shown in its ReadGeo's outliner
            if resp.hovered() && !typing && ctx.input(|i| keys::pressed(i, Act::Select3d)) {
                if let Some(v) = self.view3d.as_mut() {
                    v.select = !v.select;
                    if !v.select {
                        v.picked = None;
                    }
                }
            }
            if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                if let Some(v) = self.view3d.as_mut() {
                    v.select = false;
                    v.picked = None;
                }
            }
            let click = resp.clicked().then(|| resp.interact_pointer_pos()).flatten().filter(|_| !handle_busy);
            if let (Some(p), Some(v)) = (click, self.view3d.as_ref().filter(|v| v.select)) {
                let px = [((p.x - rect.min.x) * ppp) as f64, ((p.y - rect.min.y) * ppp) as f64];
                let picked = crate::geo3d_ui::pick(&mut self.engine, v, self.graph_ui.viewed, size, px, ppp as f64);
                if let Some(pk) = &picked {
                    self.graph_ui.selected = Some(pk.node);
                    self.graph_ui.selection = [pk.node].into_iter().collect();
                    self.geo3d.reveal = pk.prim.clone();
                }
                if let Some(v) = self.view3d.as_mut() {
                    v.picked = picked;
                }
            }
        }
        if pan_drag && !v3 {
            let d = resp.drag_delta() * ppp;
            self.view_x -= d.x * self.scale;
            self.view_y -= d.y * self.scale;
        }
        if let Some(pos) = resp.hover_pos().filter(|_| !v3) {
            // smooth scrolling keeps flowing a few frames after the last notch: the tail of
            // notches given to a value field must not zoom the viewer once the pointer gets
            // here, so the smooth delta only counts after a notch made over the viewer
            let wheel_t = egui::Id::new("viewer_wheel_t");
            let (now, notch) = ctx.input(|i| (i.time, i.events.iter().any(|e| matches!(e, egui::Event::MouseWheel { .. }))));
            if notch {
                ctx.data_mut(|d| d.insert_temp(wheel_t, now));
            }
            let ours = ctx.data(|d| d.get_temp::<f64>(wheel_t)).is_some_and(|t| now - t < 0.5);
            let scroll = if ours { ctx.input(|i| i.smooth_scroll_delta.y) } else { 0.0 };
            let zoom = ctx.input(|i| i.zoom_delta());
            let factor = if scroll != 0.0 { (-scroll * 0.002).exp() } else { 1.0 / zoom };
            if factor != 1.0 {
                let sx = (pos.x - rect.min.x) * ppp;
                let sy = (pos.y - rect.min.y) * ppp;
                let ix = self.view_x + sx * self.scale;
                let iy = self.view_y + sy * self.scale;
                self.scale = (self.scale * factor).clamp(1.0 / 64.0, 512.0);
                self.view_x = ix - sx * self.scale;
                self.view_y = iy - sy * self.scale;
            }
        }

        // wipe handles (before the image, so that line and image agree on this frame): the A/B
        // compare of the viewer inputs, or compare versions with the Read on A's version for
        // this computation (the two never run together: they share the viewer's B image)
        let mut cmp_b_view: Option<compare::BView> = None;
        let mut stereo_b = false;
        if !v3 {
            self.compare.input(ui, rect);
            self.compare.begin(&mut self.engine);
        }
        // 3D view: rendered at the viewer's size, one image pixel per screen pixel
        let (img_w, img_h) = if v3 { (((rect.width() * ppp).round() as u32).max(1), ((rect.height() * ppp).round() as u32).max(1)) } else { self.viewed_size() };
        let (vx, vy, vs) = if v3 { (0.0, 0.0, 1.0) } else { (self.view_x, self.view_y, self.scale) };
        let levels = level_count(img_w, img_h);
        let vp_w = rect.width() * ppp;
        let vp_h = rect.height() * ppp;
        let ideal = (self.scale.max(1.0).log2().floor() as u32).max(if self.prefs.proxy_enabled { self.proxy } else { 0 }).min(levels - 1);
        // sequence viewed at full resolution: the proxy during playback, or as long as the
        // full resolution of the frame is not decoded (in background) — the UI never waits
        // (A/B compare: B's sequence counts too, it is computed at the same level)
        let b_node = if v3 { None } else { self.compare.b_input_node(&self.engine.graph) };
        let seq_view = {
            let dep = self.engine.seq_dependent();
            self.graph_ui.viewed.into_iter().chain(b_node).any(|v| dep.contains(&v))
        };
        // (a capture plays at the level the viewer needs, as when stopped)
        let playing = self.timeline.playing != 0 && !self.capturing();
        self.want_full = ideal == 0 && seq_view && !playing;
        let full_ready = !seq_view || self.engine.frame_is_ready_at(self.engine.graph.frame, 0);
        // (an image sequence's comes with the read-ahead's orders, `want_full`; a movie's is asked here)
        if self.want_full && !full_ready {
            self.engine.prefetch_full_videos(self.engine.graph.frame);
            ctx.request_repaint_after(std::time::Duration::from_millis(30));
        }
        // playback: at the chosen playback level (automatic or manual); stopped: full
        // resolution as soon as it is ready
        let level = if seq_view && playing {
            ideal.max(self.play_level_now()).min(levels - 1)
        } else if ideal == 0 && seq_view && levels > 1 && !full_ready {
            1
        } else {
            ideal
        };
        let level = if v3 { 0 } else { level };
        // a heavy view is computed a slice at a time, the last image staying (fine_view.rs): one
        // node's image, looked at; everything else (playback, a capture, two images side by side)
        // is computed at once, as it is needed whole
        let sliced = !(v3 || paused || playing || seq_view)
            && !self.viewers.paused
            && !self.capturing()
            && !self.compare.on
            && !self.stereo.active(&self.engine)
            && !self.v2d.ip_on
            && self.engine.paint_only.is_none()
            && !self.region.on
            && std::env::var_os("GEAR_COMP_TEST_DISPLAY").is_none();
        if sliced {
            // (the hashes of the scene as it is now: a setting changed in this image counts)
            self.engine.graph.rehash(&self.engine.sources);
        }
        let content = self.graph_ui.viewed.and_then(|v| self.engine.graph.get(v)).map(|n| fine_view::content(n.hash, &self.layer, self.engine.graph.frame));
        let asked = ctx.input(|i| i.time) - self.last_touch < 1.0;
        let gesture = ctx.input(|i| i.pointer.any_down() && i.pointer.is_moving() || i.smooth_scroll_delta != egui::Vec2::ZERO);
        let fine_level = level;
        let level = match content {
            Some(c) if sliced => self.fine.level(c, level, levels, asked),
            _ => level,
        };
        let d = (1u32 << level) as f32;
        let (lw, lh) = level_size(img_w, img_h, level);
        // (the view is in display pixels: an anamorphic image's x is divided by its pixel aspect)
        let vpar = if v3 { 1.0 } else { par };
        let x0 = vx / vpar / d;
        let y0 = vy / d;
        let x1 = (vx + vp_w * vs) / vpar / d;
        let y1 = (vy + vp_h * vs) / d;
        let all_tiles = tiles_covering(lw, lh, x0, y0, x1, y1);
        // render region: only its tiles are computed
        let tiles = if v3 { all_tiles.clone() } else { self.region.keep_tiles(all_tiles.clone(), (img_w, img_h), level) };

        let t0 = Instant::now();
        // "paint only": the viewer shows this RotoPaint, whatever node is viewed
        let po = self.engine.paint_only.filter(|&p| matches!(self.engine.graph.get(p).map(|n| &n.kind), Some(NodeKind::RotoPaint { .. })));
        self.engine.paint_only = po;
        let project = self.engine.graph.project_size(&self.engine.sources);
        let view3d = self.view3d.as_ref().map(|v| v.view_cam(&self.engine.graph, (img_w, img_h), project).0);
        // this frame only waits for another node's image (nothing computed)
        let mut waiting = false;
        // the image on screen is this result's, seen from elsewhere: it follows the pan and zoom
        let mut moved = paused;
        // tiles left out for lack of room in the pool
        let mut missing = 0;
        let slots = if let Some(cam) = view3d {
            let scene = crate::geo3d_ui::scene_for_view(&self.engine.graph, self.graph_ui.viewed);
            self.engine.begin_frame();
            trace("3D view: begin_frame");
            let s = self.engine.eval_view3d(scene, &cam, (img_w, img_h), &tiles);
            trace("3D view: computing");
            let heavy = heavy_frame(&self.engine);
            self.engine.end_frame();
            if heavy {
                settle_card(&self.engine);
            }
            s
        } else {
            match po.or(self.graph_ui.viewed) {
            // paused: nothing computed, the image kept (moved with the pan and zoom)
            Some(_) if paused => {
                waiting = true;
                vec![NO_TILE; tiles.len()]
            }
            // another node displayed, whose layers are not decoded yet: the "Caching" screen
            // decodes them first (outside the UI thread, with progress), the image comes after
            Some(_) if self.caching_wait.is_some() => {
                ctx.request_repaint();
                waiting = true;
                vec![NO_TILE; tiles.len()]
            }
            Some(id) if self.start_caching(id, ctx) => {
                ctx.request_repaint();
                waiting = true;
                vec![NO_TILE; tiles.len()]
            }
            // a heavy view being computed while the image is dragged or zoomed: it follows the
            // mouse first
            Some(_) if sliced && level == fine_level && content.is_some_and(|c| self.fine.shows(c) && self.fine.rests(fine_view::view(c, level, self.channel, &tiles), gesture)) => {
                ctx.request_repaint();
                self.viewer_worked = true;
                (waiting, moved) = (true, true);
                vec![NO_TILE; tiles.len()]
            }
            // first image of another node in a heavy scene: one frame with the "Computing"
            // badge, which stays on screen during the computation (next frame)
            Some(id) if self.computed_view != Some(id) && self.slow_view && !sliced => {
                self.computed_view = Some(id);
                self.computing_badge = true;
                ctx.request_repaint();
                waiting = true;
                vec![NO_TILE; tiles.len()]
            }
            Some(id) => {
                self.engine.begin_frame();
                trace(&format!("viewer: frame {} ({:.1} fps), computing {} tiles level {level}", self.engine.graph.frame, self.timeline.measured_fps(), tiles.len()));
                // a Mask viewed itself: the photo with the selection in red
                // (in RGB view only: in A view, it is the mask itself)
                self.engine.mask_view = (self.channel == 0 && matches!(self.engine.graph.get(id).map(|n| &n.kind), Some(NodeKind::Mask(_)))).then_some(id);
                // a big tree zoomed in: in bands when it does not fit in video memory at once
                // input process (Alt+P): its node computed with the viewed image as its input
                let shown_id = self.ip_begin(id);
                let s = match content {
                    Some(c) if sliced && level == fine_level => {
                        let (job, max) = self.fine.next(fine_view::view(c, level, self.channel, &tiles));
                        match self.engine.eval_slice(shown_id, &self.layer, level, &tiles, job, max) {
                            Sliced::Done(s) => s,
                            Sliced::More => {
                                (waiting, moved) = (true, self.fine.shows(c));
                                vec![NO_TILE; tiles.len()]
                            }
                            Sliced::Stuck => self.engine.eval_fit(shown_id, &self.layer, level, &tiles),
                        }
                    }
                    _ => self.engine.eval_fit(shown_id, &self.layer, level, &tiles),
                };
                self.engine.mask_view = None;
                // compare versions: B's tiles of the same view, in the same frame; both held
                cmp_b_view = self.compare.eval_b(&mut self.engine, id, &self.layer, level, (vx / vpar, vy, vs), (vp_w / vpar, vp_h));
                // stereo display (the A/B compare off): the other view's tiles, as B
                if cmp_b_view.is_none() && !v3 {
                    cmp_b_view = self.stereo.eval_other(&mut self.engine, id, &self.layer, level, (vx / vpar, vy, vs), (vp_w / vpar, vp_h));
                    stereo_b = cmp_b_view.is_some();
                }
                match &cmp_b_view {
                    Some(b) => self.engine.hold(&[s.as_slice(), b.slots.as_slice()].concat()),
                    // (a view not whole yet: the tiles of the image on screen stay held)
                    None if waiting => {}
                    None => self.engine.hold(&s),
                }
                self.ip_end();
                {
                    let st = self.engine.stats;
                    trace(&format!(
                        "viewer: computing done — {} dispatches, {} jobs, {} uploads ({:.1} ms reading layers, {:.1} ms upload), {} hits, {} evictions, {} missing, pool {}/{}",
                        st.dispatches, st.jobs, st.uploads, st.load_us as f64 / 1000.0, st.upload_us as f64 / 1000.0, st.cache_hits, st.evictions, st.out_of_memory, self.engine.used_slots(), self.engine.slots
                    ));
                }
                {
                    let st = self.engine.stats;
                    self.viewer_worked = st.dispatches + st.jobs + st.uploads > 0;
                    missing = st.out_of_memory;
                }
                let heavy = heavy_frame(&self.engine);
                self.engine.end_frame();
                trace("viewer: end_frame");
                if heavy {
                    settle_card(&self.engine);
                }
                if let Some(c) = content.filter(|_| sliced) {
                    let ms = t0.elapsed().as_secs_f32() * 1000.0;
                    if waiting {
                        self.fine.slice_took(ms);
                        self.fine.more(c);
                        self.viewer_worked = true;
                        ctx.request_repaint();
                        if self.fine.late() {
                            computing_badge(ctx, rect);
                        }
                    } else if level != fine_level {
                        self.fine.coarse(c);
                        self.viewer_worked = true;
                        ctx.request_repaint();
                    } else {
                        self.fine.done(c, ms, heavy);
                    }
                } else {
                    self.fine.stop();
                }
                if let Some((field, r)) = self.pipette_pick.take() {
                    self.apply_pipette(ctx, field, id, r);
                }
                s
            }
            None => vec![NO_TILE; tiles.len()],
        }
        };
        self.eval_ms = t0.elapsed().as_secs_f32() * 1000.0;
        // for a capture: this frame entirely computed, at the level the view needs (no proxy
        // standing in for a frame not decoded yet), nothing left out
        if let Some(run) = self.launch.capture.as_mut() {
            let complete = !waiting && (v3 || level == ideal) && missing == 0;
            run.view = Some((self.engine.graph.frame, complete));
        }
        self.compare.end(&mut self.engine);
        if self.computing_badge {
            self.computing_badge = false;
            if let Some(vr) = self.viewer_rect {
                computing_badge(ctx, vr);
            }
        } else {
            self.computed_view = po.or(self.graph_ui.viewed);
            self.slow_view = self.eval_ms > 300.0;
        }
        display_drive(self, &slots, level, levels, img_w, img_h, vp_w, vp_h, ctx);
        diag_frame(self, &slots, level);
        // GEAR_COMP_TEST_TWEAK: the viewer's tiles as computed, compared at the end of the frame
        if std::env::var_os("GEAR_COMP_TEST_TWEAK").is_some() {
            let sums: Vec<u64> = self.engine.read_tiles_half(&slots).iter().map(|w| words_sum(w)).collect();
            TWEAK_SEEN.with(|t| *t.borrow_mut() = Some((slots.clone(), sums)));
        }
        self.last_level = level;
        self.last_tiles = tiles.len();

        // render region: around it, the image as it was when the region was turned on (its tiles
        // kept in video memory), nothing computed there
        let shown_node = self.engine.paint_only.or(self.graph_ui.viewed);
        let region_on = !v3 && tiles.len() != all_tiles.len();
        if !region_on {
            self.region_frozen = None;
            if !v3 && !waiting {
                self.last_full = Some(RegionImage { node: shown_node, level, tiles: tiles.clone(), slots: slots.clone() });
            }
        } else if self.region_frozen.is_none() {
            self.region_frozen = self.last_full.take();
        }
        let (tiles, slots) = if region_on {
            let frozen = self.region_frozen.as_ref().filter(|f| f.level == level && f.node == shown_node);
            let all: Vec<adam_engine::TileRef> = all_tiles
                .iter()
                .map(|c| match tiles.iter().position(|x| x == c) {
                    Some(k) => slots[k],
                    None => frozen.and_then(|f| f.tiles.iter().position(|x| x == c).map(|k| f.slots[k])).unwrap_or(NO_TILE),
                })
                .collect();
            if cmp_b_view.is_none() {
                self.engine.hold(&all);
            }
            (all_tiles, all)
        } else {
            (tiles, slots)
        };
        let mut table = gpu::tile_table(&tiles, &slots);

        let mut params = Params {
            img_w: lw,
            img_h: lh,
            level,
            channel: self.channel,
            view_x: vx,
            view_y: vy,
            scale: vs,
            exposure: self.exposure,
            vp_x: rect.min.x * ppp,
            vp_y: rect.min.y * ppp,
            vp_w,
            vp_h,
            display_mode: self.display_mode,
            lut_size: LUT_SIZE,
            shaper_lo: adam_ocio::SHAPER_LO,
            shaper_hi: adam_ocio::SHAPER_HI,
            bg: VIEWER_BGS[self.viewer_bg.min(VIEWER_BGS.len() - 1)].1,
            ..bytemuck::Zeroable::zeroed()
        };
        if !v3 {
            self.review.fill_params(&mut params);
            // matte overlay (M) and pixel aspect (viewer2d.rs)
            self.fill_viewer2d_params(&mut params);
            // compare versions, when on, sets the compare fields itself
            self.compare.fill_params(&mut params, rect, ppp, cmp_b_view.as_ref());
            if stereo_b {
                self.stereo.fill_params(&mut params, &self.engine, img_w, cmp_b_view.as_ref());
            }
            // clone onion skin (T): the image over itself, half seen through, shifted by the
            // clone offset (the source shows where it will be painted)
            if paint_kind == 2 && self.brush.on && self.brush.tool == PaintTool::Clone && self.brush.extras.onion && params.compare == 0 {
                if let Some(o) = self.brush.clone_off {
                    params.compare = 7;
                    params.wipe = [o[0] / vs, o[1] / vs, 0.0, 0.0];
                    params.blend = 0.5;
                }
            }
        } else {
            params.gamma = self.review.gamma;
            params.overlay = self.review.overlay;
            // the 3D view's own background (its settings), else the viewer's
            if let Some(c) = self.view3d.as_ref().and_then(|v| v.opts.background) {
                params.bg = [c[0], c[1], c[2], 1.0];
            }
        }
        // waiting for another node's first image: the last image stays on screen (its tiles are
        // still in video memory, nothing was computed since), placed in today's viewer
        if waiting && !v3 {
            if let Some((t, p)) = &self.last_shown {
                table = t.clone();
                params = gpu::Params { vp_x: params.vp_x, vp_y: params.vp_y, vp_w: params.vp_w, vp_h: params.vp_h, exposure: params.exposure, ..*p };
                if moved {
                    (params.view_x, params.view_y, params.scale) = (vx, vy, vs);
                }
            }
        } else if !v3 {
            self.last_shown = Some((table.clone(), params));
        }
        let table_b = cmp_b_view.map(|b| b.table);
        trace("viewer: before the display callback");
        if self.graph_ui.viewed.is_some() {
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(rect, ViewerCallback { params, table, table_b, lut_upload: self.lut_pending.take(), scope: self.scopes.wanted(ui.ctx()), pools: (self.engine.pool_generation, self.engine.pool_buffers().to_vec()), slot: 0 }));
            self.last_viewer_rect = Some(rect);
            self.paused_mark(ui, rect);
        } else {
            // nothing in the viewer: no stand-in image at a wild zoom, a word on how to get one,
            // on the background chosen for the viewer (right-click), as around an image
            let p = ui.painter_at(rect);
            let bg = VIEWER_BGS[self.viewer_bg.min(VIEWER_BGS.len() - 1)].1;
            let u8c = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            let light = if bg[3] > 0.5 {
                p.rect_filled(rect, 0.0, egui::Color32::from_rgb(u8c(bg[0]), u8c(bg[1]), u8c(bg[2])));
                bg[0] > 0.35
            } else {
                // the checkerboard of the viewer's shader: 16 px squares, greys 0.11 and 0.14
                let (a, b) = (egui::Color32::from_gray(u8c(0.11)), egui::Color32::from_gray(u8c(0.14)));
                p.rect_filled(rect, 0.0, a);
                let mut y = rect.min.y;
                let mut row = 0;
                while y < rect.max.y {
                    let mut x = rect.min.x + if row % 2 == 0 { 16.0 } else { 0.0 };
                    while x < rect.max.x {
                        p.rect_filled(egui::Rect::from_min_size(egui::pos2(x, y), egui::vec2(16.0, 16.0)), 0.0, b);
                        x += 32.0;
                    }
                    y += 16.0;
                    row += 1;
                }
                false
            };
            let weak = if light { egui::Color32::from_gray(25) } else { egui::Color32::from_gray(150) };
            let c = rect.center();
            p.text(c - egui::vec2(0.0, 12.0), egui::Align2::CENTER_CENTER, t("Nothing in the viewer yet"), egui::FontId::proportional(16.0), weak);
            p.text(c + egui::vec2(0.0, 12.0), egui::Align2::CENTER_CENTER, t("Select a node and press 1, or drop an image or a clip here."), egui::FontId::proportional(13.0), weak);
            // the file given at start that could not be opened, and why (the message line's bubble is gone in
            // four seconds, behind the splash or under the next message)
            if let Some(e) = STARTUP_ERROR.get() {
                let warn = crate::gear_theme::look().pal.warn;
                let g = p.layout(e.clone(), egui::FontId::proportional(13.0), warn, (rect.width() - 48.0).max(120.0));
                p.galley(egui::pos2(c.x - g.size().x * 0.5, c.y + 34.0), g, warn);
            }
        }
        // right-click: viewer background around the image (Ctrl+right click clears the sampled
        // region instead)
        let mut menu_msg = None;
        let ctrl_right = resp.secondary_clicked() && ctx.input(|i| i.modifiers.command);
        if !ctrl_right {
            resp.context_menu(|ui| {
                if let Some(v) = self.view3d.as_mut() {
                    menu_msg = crate::view3d_tools::context_menu(ui, v, &self.engine.graph);
                }
                ui.label(egui::RichText::new(t("Viewer background")).strong());
                for (k, (name, _)) in VIEWER_BGS.iter().enumerate() {
                    if crate::theme::radio(ui, self.viewer_bg == k, t(*name)).clicked() {
                        self.viewer_bg = k;
                        save_viewer_bg(k);
                        ui.close();
                    }
                }
            });
        }
        // the 3D view's settings window (Shift+S); its settings kept in the preferences once
        // the mouse is released
        if let Some(v) = self.view3d.as_mut() {
            if let Some(m) = crate::view3d_tools::settings_window(ctx, v, &self.engine.graph).or(menu_msg) {
                self.message = m;
            }
            if v.opts != self.prefs.view3d && !ctx.input(|i| i.pointer.any_down()) {
                self.prefs.view3d = v.opts.clone();
                self.prefs.save();
            }
        }
        // (copies of the view: the closures do not hold `self`)
        let (vx0, vy0, k) = (self.view_x, self.view_y, ppp * self.scale);
        let to_img = |p: egui::Pos2| -> [f32; 2] { [(vx0 + (p.x - rect.min.x) * k) / par, vy0 + (p.y - rect.min.y) * k] };
        let to_scr = |q: [f32; 2]| egui::pos2(rect.min.x + (q[0] * par - vx0) / k, rect.min.y + (q[1] - vy0) / k);
        // the main window's viewer, for an outside agent's drags (viewer_drag)
        if ctx.viewport_id() == egui::ViewportId::ROOT {
            viewer_drag::note_view(viewer_drag::View { rect, view: [self.view_x, self.view_y], px_per_pt: ppp * self.scale, height: self.viewed_size().1 as f32, par });
        }
        // composition guide from the viewer bar, on the frame of the viewed image (Q hides it)
        if self.prefs.view_guide > 0 && self.graph_ui.viewed.is_some() && !self.v2d.overlays_off {
            let (w, h) = self.viewed_size();
            let frame = egui::Rect::from_two_pos(to_scr([0.0, 0.0]), to_scr([w as f32, h as f32]));
            let g = geo_ui::Guides::choice(self.prefs.view_guide, self.prefs.view_guide_grid, self.prefs.view_guide_orient);
            geo_ui::draw_guides(&ui.painter().with_clip_rect(rect), frame, &g);
        }
        // aspect mask (2.39, 1.85…) on the frame of the viewed image
        if let (Some((name, aspect)), Some(_), false) = (geo_ui::MASK_CHOICES.get(self.prefs.view_mask as usize).filter(|m| m.1 > 0.0), self.graph_ui.viewed, v3) {
            let (w, h) = self.viewed_size();
            let frame = egui::Rect::from_two_pos(to_scr([0.0, 0.0]), to_scr([w as f32, h as f32]));
            geo_ui::draw_mask(&ui.painter().with_clip_rect(rect), frame, *aspect, self.prefs.view_mask_dark, name);
        }
        // render region: its frame, edges and tag (Alt+R over the viewer)
        if !v3 && self.graph_ui.viewed.is_some() {
            let size = self.viewed_size();
            // GEAR_COMP_TEST_REGION: the region on from the first image (test screenshots)
            if std::env::var_os("GEAR_COMP_TEST_REGION").is_some() && self.region.rect.is_none() {
                (self.region.on, self.region.rect) = (true, Some([0.25, 0.25, 0.75, 0.75]));
            }
            if resp.hovered() {
                self.region.shortcut(ctx);
            }
            // (Q: its frame and handles hidden; the region still limits the computation)
            if !self.v2d.overlays_off {
                self.region.ui(ctx, &full_resp, &ui.painter_at(rect), size, &to_img, &to_scr);
            }
        }
        // false colour legend
        if !v3 {
            self.review.draw(&ui.painter_at(rect), rect);
            // the sampled region (Ctrl+Shift+drag) and the tags of the viewer tools in use
            self.sample_draw(ui, rect, &to_scr);
            self.viewer2d_tags(ui, rect);
        }
        // shapes of the selected Roto, editable in the viewer
        if paint_kind == 3 {
            if let Some(rid) = self.graph_ui.selected {
                self.roto.bind(rid);
                let frame = self.engine.graph.frame;
                if let Some(n) = self.engine.graph.get_mut(rid) {
                    if let NodeKind::Roto { shapes, .. } = &mut n.kind {
                        if let Some(m) = self.roto.ui(ctx, &resp, ui.painter(), shapes, frame, &to_img, &to_scr) {
                            self.message = m;
                        }
                        // a deleted shape or point takes its keys along
                        self.roto.take_removed(&mut n.anim, "/kind/Roto/shapes");
                    }
                }
            }
        }
        trace("viewer: overlays");
        if let Some(p) = self.engine.paint_only {
            let name = self.engine.graph.get(p).map(|n| n.name.clone()).unwrap_or_default();
            let txt = fill(t("PAINT ONLY — {}   (Alt + click on the node to go back)"), &[&name]);
            let at = rect.left_top() + egui::vec2(10.0, 10.0);
            let galley = ui.painter().layout_no_wrap(txt, egui::FontId::proportional(13.0), egui::Color32::from_rgb(255, 200, 90));
            ui.painter().rect_filled(egui::Rect::from_min_size(at, galley.size()).expand(5.0), 4.0, egui::Color32::from_black_alpha(190));
            ui.painter().galley(at, galley, egui::Color32::WHITE);
        }
        // review annotations (above the image, never exported)
        {
            let (frame, seq) = (self.engine.graph.frame, self.tl_range.is_some());
            self.annot.ui(ctx, &resp, &ui.painter_at(rect), &mut self.engine.graph.annotations, frame, seq, &to_img, &to_scr, ppp * self.scale);
        }
        // Mask, pen tool: shapes editable like the Roto ones
        if paint_kind == 9 && self.mask_tool == 1 {
            if let Some(rid) = self.graph_ui.selected {
                self.roto.bind(rid);
                let frame = self.engine.graph.frame;
                if let Some(n) = self.engine.graph.get_mut(rid) {
                    if let NodeKind::Mask(mp) = &mut n.kind {
                        if let Some(m) = self.roto.ui(ctx, &resp, ui.painter(), &mut mp.shapes, frame, &to_img, &to_scr) {
                            self.message = m;
                        }
                        // a deleted shape or point takes its keys along
                        self.roto.take_removed(&mut n.anim, "/kind/Mask/shapes");
                    }
                }
            }
        }
        // Mask, selection tools: rectangle, ellipse, lasso dragged on the image
        if paint_kind == 9 && (3..=5).contains(&self.mask_tool) {
            let (pressed, down, released, mods) = ctx.input(|i| (i.pointer.primary_pressed(), i.pointer.primary_down(), i.pointer.primary_released(), i.modifiers));
            let pos = ctx.input(|i| i.pointer.interact_pos());
            if let (true, Some(p)) = (pressed && resp.hovered() && !mods.command, pos) {
                let mode = if mods.alt { 2 } else if mods.shift { 1 } else { 0 };
                self.marquee = Some((vec![to_img(p)], mode));
            }
            if let (Some((pts, _)), true, Some(p)) = (self.marquee.as_mut(), down, pos) {
                let q = to_img(p);
                if self.mask_tool == 5 {
                    // lasso: a point every 2 screen pixels
                    if pts.last().is_none_or(|l| to_scr(*l).distance(p) >= 2.0) {
                        pts.push(q);
                    }
                } else {
                    pts.truncate(1);
                    pts.push(q);
                }
            }
            if let Some((pts, _)) = &self.marquee {
                let st = egui::Stroke::new(1.5, egui::Color32::from_rgb(255, 210, 60));
                let painter = ui.painter_at(rect);
                if let Some(s) = marquee_shape(self.mask_tool, pts, false) {
                    let mut line: Vec<egui::Pos2> = s.polyline().into_iter().map(to_scr).collect();
                    if let Some(f) = line.first().copied() {
                        line.push(f);
                    }
                    painter.add(egui::Shape::line(line, st));
                }
            }
            if released {
                if let Some((pts, mode)) = self.marquee.take() {
                    if let Some(NodeKind::Mask(mp)) = self.graph_ui.selected.and_then(|s| self.engine.graph.get_mut(s)).map(|n| &mut n.kind) {
                        if mode == 0 {
                            mp.shapes.retain(|s| !is_marquee(s));
                        }
                        if let Some(mut s) = marquee_shape(self.mask_tool, &pts, mode == 2) {
                            s.name = format!("Selection {}", mp.shapes.iter().filter(|s| is_marquee(s)).count() + 1);
                            mp.shapes.push(s);
                        }
                        self.graph_ui.acted = true;
                    }
                }
            }
        }
        trace("viewer: Ramp_P: dragging a marker");
        // Ramp_P: dragging a marker moves it, the 3D position follows the pass under the mouse
        if paint_kind == 10 {
            if let Some(sel) = self.graph_ui.selected {
                let (layer, picks) = match self.engine.graph.get(sel).map(|n| &n.kind) {
                    Some(NodeKind::RampP(rp)) => (rp.layer.clone(), [rp.pick0, rp.pick1]),
                    Some(NodeKind::DataMask(dm)) => (dm.layer.clone(), [dm.pick0, dm.pick1]),
                    _ => (String::new(), [None, None]),
                };
                let pointer = ctx.input(|i| i.pointer.interact_pos());
                if let (true, Some(pos)) = (resp.hovered() && ctx.input(|i| i.pointer.primary_pressed()) && !ctx.input(|i| i.modifiers.command), pointer) {
                    self.rampp_drag = (0..2u8).find(|&k| picks[k as usize].is_some_and(|q| to_scr(q).distance(pos) < 10.0));
                }
                if !ctx.input(|i| i.pointer.primary_down()) {
                    self.rampp_drag = None;
                }
                if let (Some(k), Some(pos)) = (self.rampp_drag, pointer) {
                    let ip = to_img(pos);
                    let inside = ip[0] >= 0.0 && ip[1] >= 0.0;
                    let sampled = if inside { self.engine.sample_layer(sel, &layer, ip[0] as u32, ip[1] as u32) } else { None };
                    // outside the image (no pass): the 3D axis is extended in a straight line, in
                    // proportion to the screen distance from the other marker
                    let sampled = sampled.or_else(|| {
                        let (pts, pk) = match self.engine.graph.get(sel).map(|n| &n.kind) {
                            Some(NodeKind::RampP(rp)) => ([rp.p0, rp.p1], [rp.pick0, rp.pick1]),
                            Some(NodeKind::DataMask(dm)) => ([dm.pos, dm.end], [dm.pick0, dm.pick1]),
                            _ => return None,
                        };
                        let (me, other) = (k as usize, 1 - k as usize);
                        let (cur, oth) = (pk[me]?, pk[other]?);
                        let d0 = ((cur[0] - oth[0]).powi(2) + (cur[1] - oth[1]).powi(2)).sqrt();
                        let d1 = ((ip[0] - oth[0]).powi(2) + (ip[1] - oth[1]).powi(2)).sqrt();
                        if d0 < 1.0 {
                            return None;
                        }
                        let r = d1 / d0;
                        let (a, b) = (pts[other], pts[me]);
                        Some([a[0] + (b[0] - a[0]) * r, a[1] + (b[1] - a[1]) * r, a[2] + (b[2] - a[2]) * r, 0.0])
                    });
                    {
                        if let Some(v) = sampled {
                            match self.engine.graph.get_mut(sel).map(|n| &mut n.kind) {
                                Some(NodeKind::RampP(rp)) => {
                                    if k == 0 {
                                        rp.p0 = [v[0], v[1], v[2]];
                                        rp.pick0 = Some(ip);
                                    } else {
                                        rp.p1 = [v[0], v[1], v[2]];
                                        rp.pick1 = Some(ip);
                                    }
                                }
                                Some(NodeKind::DataMask(dm)) => {
                                    if k == 0 {
                                        dm.pos = [v[0], v[1], v[2]];
                                        dm.pick0 = Some(ip);
                                    } else {
                                        dm.end = [v[0], v[1], v[2]];
                                        dm.pick1 = Some(ip);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                if resp.hovered() && picks.iter().flatten().any(|q| resp.hover_pos().is_some_and(|h| to_scr(*q).distance(h) < 10.0)) {
                    ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
                }
            }
        }
        // Ramp_P: markers of the clicked points (start 0, end 1)
        let markers = match self.graph_ui.selected.and_then(|s| self.engine.graph.get(s)).map(|n| &n.kind) {
            Some(NodeKind::RampP(rp)) => Some((rp.pick0, rp.pick1)),
            Some(NodeKind::DataMask(dm)) if dm.shape == adam_engine::DataShape::Gradient => Some((dm.pick0, dm.pick1)),
            _ => None,
        };
        if let Some((p0, p1)) = markers {
            let (a, b) = (p0.map(&to_scr), p1.map(&to_scr));
            if let (Some(a), Some(b)) = (a, b) {
                ui.painter().line_segment([a, b], egui::Stroke::new(3.0, egui::Color32::from_black_alpha(150)));
                ui.painter().line_segment([a, b], egui::Stroke::new(1.2, egui::Color32::from_rgb(255, 200, 60)));
            }
            for (q, label) in [(a, "0"), (b, "1")] {
                if let Some(q) = q {
                    ui.painter().circle_filled(q, 6.0, egui::Color32::from_rgb(255, 200, 60));
                    ui.painter().circle_stroke(q, 6.0, egui::Stroke::new(1.5, egui::Color32::BLACK));
                    ui.painter().text(q + egui::vec2(9.0, -9.0), egui::Align2::LEFT_BOTTOM, label, egui::FontId::proportional(13.0), egui::Color32::WHITE);
                }
            }
        }
        trace("viewer: rig A / B of the selected Flare");
        // rig A / B of the selected Flare
        if paint_kind == 5 {
            if let Some(NodeKind::Flare(fp)) = self.graph_ui.selected.and_then(|s| self.engine.graph.get_mut(s)).map(|n| &mut n.kind) {
                self.flare.ui(ctx, &resp, ui.painter(), fp, &to_img, &to_scr);
            }
        }
        // geometry nodes: handles in the viewer (format of the viewed image)
        if (6..=8).contains(&paint_kind) {
            if let Some(sel) = self.graph_ui.selected {
                let view_size = self.viewed_size();
                let in_size = self.engine.graph.passthrough(sel).map(|i| self.engine.graph.size(i, &self.engine.sources)).unwrap_or(view_size);
                let out_size = self.engine.graph.size(sel, &self.engine.sources);
                match self.engine.graph.get_mut(sel).map(|n| &mut n.kind) {
                    Some(NodeKind::Transform(tp)) => self.geo.transform(ctx, &resp, ui.painter(), tp, in_size, &to_img, &to_scr),
                    Some(NodeKind::Crop(cp)) => self.geo.crop(ctx, &resp, ui.painter(), cp, in_size, &to_img, &to_scr),
                    Some(NodeKind::CropFactor(cf)) => self.geo.crop_factor(ctx, &resp, ui.painter(), cf, out_size, &to_img, &to_scr),
                    _ => {}
                }
            }
        }
        // clicks of the selected Matte, on the frame shown (the brush off)
        if paint_kind == 16 && !self.brush.on {
            if let Some(sel) = self.graph_ui.selected {
                let in_size = self.engine.graph.passthrough(sel).map(|i| self.engine.graph.size(i, &self.engine.sources)).unwrap_or(self.viewed_size());
                let frame = self.engine.graph.frame;
                if let Some(n) = self.engine.graph.get_mut(sel) {
                    let uid = n.uid;
                    if let NodeKind::Matte(mp) = &mut n.kind {
                        self.matte.viewer(ctx, &resp, ui.painter(), uid, mp, frame, in_size, &to_img, &to_scr);
                    }
                }
            }
        }
        // tracks of the selected Tracker, editable in the viewer
        if paint_kind == 12 {
            if let Some(sel) = self.graph_ui.selected {
                let in_size = self.engine.graph.passthrough(sel).map(|i| self.engine.graph.size(i, &self.engine.sources)).unwrap_or(self.viewed_size());
                let frame = self.engine.graph.frame;
                if let Some(NodeKind::Tracker(tp)) = self.engine.graph.get_mut(sel).map(|n| &mut n.kind) {
                    self.tracker.ui(ctx, &resp, ui.painter(), tp, frame, in_size, &to_img, &to_scr);
                }
            }
        }
        // the point or region of the selected Measure, editable in the viewer
        if paint_kind == 18 {
            if let Some(sel) = self.graph_ui.selected {
                let in_size = self.engine.graph.passthrough(sel).map(|i| self.engine.graph.size(i, &self.engine.sources)).unwrap_or(self.viewed_size());
                if let Some(NodeKind::Measure(mp)) = self.engine.graph.get_mut(sel).map(|n| &mut n.kind) {
                    self.measure.viewer(ctx, &resp, ui.painter(), mp, in_size, &to_img, &to_scr);
                }
            }
        }
        // the box of the object picked goes with its selection (another node chosen)
        if let Some(v) = self.view3d.as_mut() {
            if v.picked.as_ref().is_some_and(|p| self.graph_ui.selected != Some(p.node)) {
                v.picked = None;
            }
        }
        // cards of a viewed Render3D, outlined through its camera; 3D view: grid, cards, cameras
        if let Some(v) = &self.view3d {
            let cards = crate::geo3d_ui::scene_for_view(&self.engine.graph, self.graph_ui.viewed).map(|s| adam_engine::geo3d::scene_of(&self.engine.graph, &self.engine.sources, s)).unwrap_or_default();
            v.draw(ui.painter(), &self.engine.graph, &self.engine.sources, &cards, self.graph_ui.selected, rect, ppp, (img_w, img_h));
            // the handle of the selected object, and the soft selection around it
            let project = self.engine.graph.project_size(&self.engine.sources);
            if let Some(scr) = crate::view3d_tools::Screen::new(v.view_cam(&self.engine.graph, (img_w, img_h), project).0, (img_w, img_h), rect, ppp) {
                let scene = crate::geo3d_ui::scene_for_view(&self.engine.graph, self.graph_ui.viewed);
                crate::view3d_tools::draw_handles(&ui.painter().with_clip_rect(rect), v, &self.engine.graph, &self.engine.sources, scene, self.graph_ui.selected, &scr);
            }
            let hint = egui::Color32::from_gray(200);
            ui.painter().text(rect.left_top() + egui::vec2(10.0, 8.0), egui::Align2::LEFT_TOP, t("3D view · Tab: back to 2D · left: orbit, middle / Shift: pan, Ctrl+Shift: roll, wheel: zoom, F: frame · S: select"), egui::FontId::proportional(12.0), hint);
            ui.painter().text(
                rect.left_top() + egui::vec2(10.0, 24.0),
                egui::Align2::LEFT_TOP,
                t("Right-click: orthographic views, handles, soft selection, camera lock, settings (their keys: F1)"),
                egui::FontId::proportional(12.0),
                hint,
            );
            // what the view is: perspective or which side, locked to a camera, soft selection
            let mut state = match v.ortho {
                Some(o) => fill(t("{} (orthographic)"), &[&t(o.label())]),
                None => t("Perspective").to_string(),
            };
            if let Some(n) = v.through.filter(|_| v.lock).and_then(|c| self.engine.graph.get(c)) {
                state.push_str(&format!(" · {}", fill(t("locked to {}"), &[&n.name])));
            }
            if v.opts.soft.on {
                state.push_str(&format!(" · {}", fill(t("soft selection {}"), &[&format!("{:.2}", v.opts.soft.radius)])));
            }
            ui.painter().text(rect.right_top() + egui::vec2(-10.0, 8.0), egui::Align2::RIGHT_TOP, state, egui::FontId::proportional(13.0), egui::Color32::from_rgb(255, 210, 60));
            if v.select {
                let msg = match v.picked.as_ref() {
                    Some(p) => {
                        let name = self.engine.graph.get(p.node).map(|n| n.name.clone()).unwrap_or_default();
                        match &p.prim {
                            Some(prim) => format!("{name}  {prim}"),
                            None => name,
                        }
                    }
                    None => t("click on an object (S or Esc: done)").to_string(),
                };
                ui.painter().text(rect.left_top() + egui::vec2(10.0, 42.0), egui::Align2::LEFT_TOP, format!("{} · {msg}", t("Selection")), egui::FontId::proportional(13.0), egui::Color32::from_rgb(255, 210, 60));
            }
        } else if let Some(v) = self.graph_ui.viewed {
            crate::geo3d_ui::overlay(ui.painter(), &self.engine.graph, &self.engine.sources, v, self.graph_ui.selected, &to_scr);
        }
        // tracks and solved points of the selected CameraTracker; a click selects a track
        if paint_kind == 17 {
            if let Some(sel) = self.graph_ui.selected {
                let in_size = self.engine.graph.passthrough(sel).map(|i| self.engine.graph.size(i, &self.engine.sources)).unwrap_or(self.viewed_size());
                let frame = self.engine.graph.frame;
                if let Some(NodeKind::CameraTracker(cp)) = self.engine.graph.get(sel).map(|n| &n.kind) {
                    self.camtrack.ui(ctx, &resp, ui.painter(), cp, frame, in_size, &to_img, &to_scr);
                }
            }
        }
        // polygon and plane of the selected PlanarTracker, editable in the viewer
        if paint_kind == 14 {
            if let Some(sel) = self.graph_ui.selected {
                let in_size = self.engine.graph.passthrough(sel).map(|i| self.engine.graph.size(i, &self.engine.sources)).unwrap_or(self.viewed_size());
                let frame = self.engine.graph.frame;
                if let Some(NodeKind::PlanarTracker(pp)) = self.engine.graph.get_mut(sel).map(|n| &mut n.kind) {
                    self.planar.ui(ctx, &resp, ui.painter(), pp, frame, in_size, &to_img, &to_scr);
                }
            }
        }
        // points of the selected CornerPin, editable in the viewer
        if paint_kind == 13 {
            if let Some(sel) = self.graph_ui.selected {
                let in_size = self.engine.graph.passthrough(sel).map(|i| self.engine.graph.size(i, &self.engine.sources)).unwrap_or(self.viewed_size());
                if let Some(NodeKind::CornerPin(cp)) = self.engine.graph.get_mut(sel).map(|n| &mut n.kind) {
                    self.cornerpin.ui(ctx, &resp, ui.painter(), cp, in_size, &to_img, &to_scr);
                }
            }
        }
        // grids of the selected GridWarp, editable in the viewer
        if paint_kind == 11 {
            if let Some(sel) = self.graph_ui.selected {
                let in_size = self.engine.graph.passthrough(sel).map(|i| self.engine.graph.size(i, &self.engine.sources)).unwrap_or(self.viewed_size());
                if let Some(NodeKind::GridWarp(gp)) = self.engine.graph.get_mut(sel).map(|n| &mut n.kind) {
                    self.gridwarp.ui(ctx, &resp, ui.painter(), gp, in_size, &to_img, &to_scr);
                }
            }
        }
        // gradient of the selected Ramp, editable in the viewer
        if paint_kind == 4 {
            if let Some(NodeKind::Ramp(rp)) = self.graph_ui.selected.and_then(|s| self.engine.graph.get_mut(s)).map(|n| &mut n.kind) {
                self.ramp.ui(ctx, &resp, ui.painter(), rp, &to_img, &to_scr);
            }
        }
        // centre and outlines of the selected Vignette, editable in the viewer (like the radial Ramp)
        if paint_kind == 15 {
            if let Some(sel) = self.graph_ui.selected {
                let in_size = self.engine.graph.passthrough(sel).map(|i| self.engine.graph.size(i, &self.engine.sources)).unwrap_or(self.viewed_size());
                if let Some(NodeKind::ColorOp(cp)) = self.engine.graph.get_mut(sel).map(|n| &mut n.kind) {
                    self.vignette.ui(ctx, &resp, ui.painter(), &mut cp.grade, in_size, &to_img, &to_scr);
                }
            }
        }
        // clone: the source (circle at brush size, with a cross) and a straight
        // line to the target (the brush)
        if painting && paint_kind == 2 && self.brush.tool == PaintTool::Clone {
            // during a size change (Alt + right-drag), the brush stays where the gesture
            // started: so does the source
            let at = if self.brush.resizing { self.brush.preview_at } else { None };
            if let Some(h) = at.or(resp.hover_pos()).or(ctx.input(|i| i.pointer.interact_pos())) {
                let cur = to_img(h);
                let src = self.brush.clone_hold.or(self.brush.clone_off.map(|o| [cur[0] + o[0], cur[1] + o[1]]));
                if let Some(q) = src {
                    let c = to_scr(q);
                    let r = (to_scr([q[0] + self.brush.size * 0.5, q[1]]).x - c.x).abs().max(3.0);
                    let p = ui.painter();
                    for (w, col) in [(3.0, egui::Color32::from_black_alpha(150)), (1.2, egui::Color32::WHITE)] {
                        let st = egui::Stroke::new(w, col);
                        p.circle_stroke(c, r, st);
                        p.line_segment([c - egui::vec2(r.min(9.0), 0.0), c + egui::vec2(r.min(9.0), 0.0)], st);
                        p.line_segment([c - egui::vec2(0.0, r.min(9.0)), c + egui::vec2(0.0, r.min(9.0))], st);
                        if c.distance(h) > 1.0 {
                            p.line_segment([c, h], st);
                        }
                    }
                }
            }
        }
        trace("viewer: brush cursor: circle");
        // brush cursor: circle at the real size in the image (outer) and hard zone (inner)
        let brush_visible = painting;
        if brush_visible {
            // during Alt+right-drag, only the preview (fixed, where the gesture started) changes:
            // the cursor following the mouse is hidden
            if self.brush.resizing {
                ui.ctx().set_cursor_icon(egui::CursorIcon::None);
            } else if let Some(p) = resp.hover_pos() {
                let r = self.brush.size * 0.5 / self.scale / ppp;
                let refine = paint_kind == 16 && self.matte.refine_brush;
                let col = if refine { egui::Color32::from_rgb(140, 190, 230) } else if self.brush.add { egui::Color32::WHITE } else { egui::Color32::from_rgb(255, 90, 90) };
                ui.painter().circle_stroke(p, r, egui::Stroke::new(2.5, egui::Color32::from_black_alpha(160)));
                ui.painter().circle_stroke(p, r, egui::Stroke::new(1.2, col));
                ui.ctx().set_cursor_icon(egui::CursorIcon::None);
            }
            // red preview when changing size, hardness, opacity or flow (keyboard, Alt+right-click, panel)
            let now = ctx.input(|i| i.time);
            let cur = [self.brush.size, self.brush.hardness, self.brush.opacity, self.brush.flow];
            if cur != self.brush.last_settings {
                self.brush.last_settings = cur;
                self.brush.preview_until = now + 0.9;
            }
            if self.brush.resizing || now < self.brush.preview_until {
                let at = self.brush.preview_at.or(resp.hover_pos()).unwrap_or(rect.center());
                let r = self.brush.size * 0.5 / self.scale / ppp;
                brush_preview(ui.painter(), at, r, self.brush.hardness, self.brush.opacity * self.brush.flow);
                // actual paint limit
                ui.painter().circle_stroke(at, r, egui::Stroke::new(1.5, egui::Color32::from_rgb(255, 40, 40)));
                let txt = fill(
                    t("Ø {} px   hardness {} %   opacity {} %   flow {} %"),
                    &[
                        &format!("{:.0}", self.brush.size),
                        &format!("{:.0}", self.brush.hardness * 100.0),
                        &format!("{:.0}", self.brush.opacity * 100.0),
                        &format!("{:.0}", self.brush.flow * 100.0),
                    ],
                );
                let tp = at + egui::vec2(r.max(12.0) + 10.0, -8.0);
                let galley = ui.painter().layout_no_wrap(txt, egui::FontId::proportional(13.0), egui::Color32::WHITE);
                let bg = egui::Rect::from_min_size(tp, galley.size()).expand(4.0);
                ui.painter().rect_filled(bg, 3.0, egui::Color32::from_black_alpha(190));
                ui.painter().galley(tp, galley, egui::Color32::WHITE);
            }
        }
        // compare versions: names of the versions, the compare bar, the export
        if !v3 {
            let mut msg = String::new();
            self.compare.overlay(ui, rect, &mut self.engine, self.graph_path.as_deref(), &mut msg);
            if !msg.is_empty() {
                self.message = msg;
                self.msg_at = ctx.input(|i| i.time);
            }
        }
        if let Some(ir) = info_rect {
            self.info_bar(ui, &resp, rect, ir, ppp);
        }
        // a Read whose file is there but could not be read (cut short, damaged) shows black: said here for as
        // long as it does (the message line's bubble is gone in four seconds, and black looks like an image)
        if let Some(n) = self.engine.graph.viewed() {
            let warn = crate::gear_theme::look().pal.warn;
            let mut y = rect.min.y + 14.0;
            for (read, why) in self.engine.unreadable_inputs(n).into_iter().take(4) {
                // ("cannot read <file>: <why>": the reason alone, the Read is named)
                let why = why.split_once(": ").map_or(why.as_str(), |w| w.1);
                let text = fill(t("{} could not be read and shows black ({})"), &[&read, &crate::i18n::t_dyn(why)]);
                let galley = ui.painter().layout(text, egui::FontId::proportional(13.0), warn, (rect.width() - 40.0).max(120.0));
                let tp = egui::pos2(rect.min.x + 14.0, y);
                y += galley.size().y + 16.0;
                ui.painter().rect_filled(egui::Rect::from_min_size(tp, galley.size()).expand(6.0), 4.0, egui::Color32::from_black_alpha(200));
                ui.painter().galley(tp, galley, warn);
            }
        }
        trace("viewer: bubble of the last message");
        // bubble of the last message (technical info hidden)
        let age = ui.input(|i| i.time) - self.msg_at;
        if !self.prefs.show_status && age < 4.0 && !self.message.is_empty() && self.msg_at > 0.5 {
            let a = (((4.0 - age) / 0.5).min(1.0) * 255.0) as u8;
            let galley = ui.painter().layout(crate::i18n::t_dyn(&self.message), egui::FontId::proportional(13.0), egui::Color32::from_white_alpha(a), rect.width() - 40.0);
            let tp = egui::pos2(rect.min.x + 14.0, rect.max.y - 14.0 - galley.size().y);
            ui.painter().rect_filled(egui::Rect::from_min_size(tp, galley.size()).expand(6.0), 4.0, egui::Color32::from_black_alpha((a as f32 * 0.75) as u8));
            ui.painter().galley(tp, galley, egui::Color32::WHITE);
        }
        // tracking in progress: thin progress bar at the bottom of the image
        if let Some(tr) = &self.track_run {
            let span = (tr.limit - tr.start).abs().max(1) as f32;
            let done = ((tr.run.frame() - tr.start).abs() as f32 / span).clamp(0.0, 1.0);
            let fps = tr.frames as f64 / tr.t0.elapsed().as_secs_f64().max(1e-3);
            let bar = egui::Rect::from_min_max(egui::pos2(rect.min.x, rect.max.y - 4.0), rect.max);
            ui.painter().rect_filled(bar, 0.0, egui::Color32::from_black_alpha(140));
            ui.painter().rect_filled(egui::Rect::from_min_max(bar.min, egui::pos2(bar.min.x + bar.width() * done, bar.max.y)), 0.0, egui::Color32::from_rgb(255, 210, 60));
            let text = if tr.run.is_analysis() {
                fill(t("Analysing: frame {} → {} · {} frames/s · Esc to stop"), &[&tr.run.frame(), &tr.limit, &format!("{fps:.1}")])
            } else {
                fill(t("Tracking {}: frame {} → {} · {} frames/s · Esc to stop"), &[&(if tr.run.dir() > 0 { "▶" } else { "◀" }), &tr.run.frame(), &tr.limit, &format!("{fps:.1}")])
            };
            let galley = ui.painter().layout_no_wrap(text, egui::FontId::proportional(12.0), egui::Color32::WHITE);
            let tp = egui::pos2(rect.min.x + 10.0, bar.min.y - 6.0 - galley.size().y);
            ui.painter().rect_filled(egui::Rect::from_min_size(tp, galley.size()).expand(4.0), 3.0, egui::Color32::from_black_alpha(150));
            ui.painter().galley(tp, galley, egui::Color32::WHITE);
        }
    }

    /// What the timeline and the transport show, every frame (whether its card is open or not):
    /// loading, the selected node's keys (a Matte's clicked frames), its computed frames, the
    /// adjustable range of an animation without sequence.
    fn timeline_prepare(&mut self) {
        let Some(range) = self.tl_range else { return };
        self.timeline.loading = self.tl_pending.is_some();
        self.timeline.keys = self.graph_ui.selected.map(|s| self.engine.graph.key_frames(s)).unwrap_or_default();
        self.timeline.done.clear();
        if let Some(NodeKind::Matte(mp)) = self.graph_ui.selected.and_then(|s| self.engine.graph.get(s)).map(|n| n.kind.clone()) {
            self.timeline.keys.extend(mp.key_frames().into_iter().map(|k| k as f32));
            let mut done = std::collections::BTreeSet::new();
            for o in mp.objects.iter().filter(|o| !o.file.is_empty()) {
                let path = self.engine.matte_path(&o.file);
                done.extend(self.engine.mattes.frames(&path));
            }
            let doubts = mp.followed();
            self.timeline.done = done.into_iter().map(|f| (f, doubts.get(&f).copied().unwrap_or(false))).collect();
        }
        // adjustable range only for an animation without sequence
        self.timeline.anim_range = (!self.has_seq).then_some(range);
    }

    /// The timeline card: one line (Gear step 5); a single image: a thin line that says so.
    fn timeline_tab(&mut self, ui: &mut egui::Ui) {
        let rect = ui.available_rect_before_wrap();
        ui.allocate_rect(rect, egui::Sense::hover());
        let Some(range) = self.tl_range else {
            let pal = crate::gear_theme::look().pal;
            ui.painter().text(rect.left_center() + egui::vec2(28.0, 0.0), egui::Align2::LEFT_CENTER, t("Single image"), egui::FontId::proportional(12.0), pal.ink_muted);
            return;
        };
        // green = ready at the level the viewer shows now: zoomed in to full resolution, a frame
        // is green only once its full resolution is in memory (the proxy is not enough)
        let shown = if self.last_level == 0 { 0 } else { self.engine.view_level.max(1) };
        let mut io = self.engine.graph.in_out;
        let mut fps = self.engine.graph.fps;
        let cur = self.tl_pending.unwrap_or(self.engine.graph.frame);
        self.timeline.units = self.prefs.tl_units;
        // asked for the frames the cache bar draws only (one per pixel on a long range), not
        // every frame of the range
        let engine = std::cell::RefCell::new(&mut self.engine);
        let ready = |f: i32| {
            let mut e = engine.borrow_mut();
            if e.frame_is_ready_at(f, shown) {
                2
            } else if e.frame_is_local(f) {
                1
            } else {
                0
            }
        };
        let out = self.timeline.ruler_line(ui, rect, cur, range, &mut io, &mut fps, &ready);
        if self.timeline.units != self.prefs.tl_units {
            self.prefs.tl_units = self.timeline.units;
            self.prefs.save();
        }
        if let Some(r) = self.timeline.anim_range.filter(|r| *r != range) {
            self.engine.graph.anim_range = Some(r);
        }
        if let Some(f) = out {
            self.goto_frame(f);
        }
        self.engine.graph.in_out = io;
        self.engine.graph.fps = fps;
    }

    fn graph_tab(&mut self, ui: &mut egui::Ui) {
            // viewer inputs above the graph (less mouse travel); the thumbnails' switch is in
            // View and in the graph's right-click (Alt+T), the graph starts under its header
            if self.prefs.viewer_inputs_at != 0 {
                ui.horizontal(|ui| self.viewer_inputs(ui, true));
            }
            trace("graph");
            // appearance: the one being adjusted in the preferences (preview), otherwise the saved one
            self.graph_ui.style = self.dialogs.prefs.as_ref().map(|p| p.graph.clone()).unwrap_or_else(|| self.prefs.graph.clone());
            // creation shortcuts (disabled while the shortcut editor waits for a key)
            self.graph_ui.node_keys = if self.dialogs.prefs.is_some() { Default::default() } else { self.prefs.node_keys.clone() };
            // favorites: those from the preferences, unless just changed in the Tab list
            if std::mem::take(&mut self.graph_ui.favorites_changed) {
                self.prefs.node_favorites = self.graph_ui.favorites.clone();
                self.prefs.save();
            } else {
                self.graph_ui.favorites = self.prefs.node_favorites.clone();
            }
            self.graph_ui.show(ui, &mut self.engine, &self.thumbs);
            // Alt+E in the graph: the expression arrows' preference switched and saved
            if std::mem::take(&mut self.graph_ui.files.toggle_expr_links) {
                let on = self.graph_ui.style.expr_links;
                self.prefs.graph.expr_links = on;
                if let Some(p) = self.dialogs.prefs.as_mut() {
                    p.graph.expr_links = on;
                }
                self.prefs.save();
            }
            trace("graph done");
    }

    /// Tools to put into a tab group (+ button, right-click): the chosen one
    /// docks there (moved if it was open elsewhere). To detach: drag the tab out of the
    /// group. Returns true if a choice was made.
    fn window_choices(&mut self, ui: &mut egui::Ui, path: egui_dock::NodePath, here: Option<Tab>) -> bool {
        let mut done = false;
        ui.set_min_width(170.0);
        for tab in self.all_tabs() {
            if Some(tab) == here {
                continue;
            }
            if ui.button(tab.label()).clicked() {
                self.dock_add = Some((path, tab));
                done = true;
            }
        }
        if done {
            ui.close();
        }
        done
    }

    /// The dockable windows, the other viewers' panels after the first viewer's, the add-ons' last.
    pub(crate) fn all_tabs(&self) -> Vec<Tab> {
        let mut v = Tab::ALL.to_vec();
        v.splice(1..1, (1..self.engine.graph.viewer_count()).map(viewers::viewer_tab));
        v.extend(addon_panels::all().iter().map(|i| i.tab));
        v
    }

    /// Right-click menu in the empty part of a tab bar (dock held meanwhile).
    fn window_menu(&mut self, ui: &mut egui::Ui, path: egui_dock::NodePath) -> bool {
        self.window_choices(ui, path, None)
    }

    /// One step of `GEAR_COMP_TEST_AICRYPTO` (see its call).
    fn aicrypto_bench_tick(&mut self) {
        use std::sync::Mutex;
        struct Bench {
            t0: std::time::Instant,
            /// Analyses asked so far, and when the last one ended.
            asked: usize,
            ended: Option<std::time::Instant>,
            was_busy: bool,
            done_said: bool,
        }
        static B: Mutex<Option<Bench>> = Mutex::new(None);
        let env = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(d);
        let names: Vec<String> =
            std::env::var("GEAR_COMP_TEST_AICRYPTO").unwrap_or_default().split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        let (runs, gap) = (env("GEAR_COMP_TEST_AICRYPTO_RUNS", 1) as usize, env("GEAR_COMP_TEST_AICRYPTO_GAP", 5));
        let overlap = env("GEAR_COMP_TEST_AICRYPTO_OVERLAP", 0) == 1;
        let Ok(mut g) = B.lock() else { return };
        let b = g.get_or_insert_with(|| Bench { t0: std::time::Instant::now(), asked: 0, ended: None, was_busy: false, done_said: false });
        if names.is_empty() || b.t0.elapsed().as_secs() < 5 {
            return;
        }
        let busy = self.aicrypto.busy();
        let find = |e: &adam_engine::Engine, n: &str| e.graph.ids().find(|&i| e.graph.get(i).is_some_and(|x| x.name == n));
        if b.was_busy && !busy {
            b.ended = Some(std::time::Instant::now());
            let last = &names[(b.asked - 1) % names.len()];
            let status = find(&self.engine, last).and_then(|id| self.engine.graph.get(id)).and_then(|n| self.aicrypto.status_of(n.uid)).cloned();
            adam_core::session_log::line("bench", &format!("aicrypto run {}/{runs} on {last} ended: {status:?}", b.asked));
        }
        b.was_busy = busy;
        if busy {
            // a second analysis asked while one runs: refused (one at a time), nothing started
            if overlap && b.asked < runs {
                let next = &names[b.asked % names.len()];
                if let Some(id) = find(&self.engine, next) {
                    self.aicrypto.command(&mut self.engine, id, aicrypto_ui::AiCryptoCmd::Frame, None);
                }
            }
            return;
        }
        if b.asked >= runs {
            if !b.done_said {
                b.done_said = true;
                adam_core::session_log::line("bench", &format!("aicrypto runs done ({runs})"));
            }
            return;
        }
        if b.ended.is_some_and(|t| t.elapsed().as_secs() < gap) {
            return;
        }
        let name = names[b.asked % names.len()].clone();
        b.asked += 1;
        match find(&self.engine, &name) {
            Some(id) => {
                adam_core::session_log::line("bench", &format!("aicrypto run {}/{runs} on {name} asked", b.asked));
                self.aicrypto.command(&mut self.engine, id, aicrypto_ui::AiCryptoCmd::Frame, None);
                if !self.aicrypto.busy() {
                    adam_core::session_log::line("bench", &format!("aicrypto run {}/{runs} on {name} not started", b.asked));
                }
            }
            None => adam_core::session_log::line("bench", &format!("aicrypto run {}/{runs}: no node named {name}", b.asked)),
        }
    }

    fn assistant_tab(&mut self, ui: &mut egui::Ui) {
        self.assistant.ui(ui);
        if std::mem::take(&mut self.assistant.close_request) {
            self.set_assistant_open(false);
        }
    }

    /// The `render` tool's status: the render in the window, and the background renders.
    fn render_status_json(&self) -> serde_json::Value {
        let window = match &self.render_run {
            Some(r) => serde_json::json!({"running": true, "write": r.name, "id": r.id, "first": r.first, "last": r.last, "frame": r.cur, "output": r.path}),
            None => serde_json::json!({"running": false}),
        };
        let jobs: Vec<serde_json::Value> = self
            .render_queue
            .jobs
            .iter()
            .map(|j| {
                let p = j.snapshot();
                serde_json::json!({
                    "job": j.id,
                    "write": j.write,
                    "output": j.output,
                    "first": j.first,
                    "last": j.last,
                    "status": format!("{:?}", p.status).to_lowercase(),
                    "percent": p.percent,
                    "rendered": p.rendered,
                    "skipped": p.skipped,
                    "error": p.last_error,
                })
            })
            .collect();
        serde_json::json!({"window": window, "background": jobs, "refused": self.render_refused})
    }

    /// While a scene opens or the save question waits for its answer: for external agents (CLI,
    /// MCP, relay), list_ui and click_ui run, so the question can be seen and answered; any
    /// other tool is refused with the reason at once rather than left waiting without a word.
    fn serve_while_waiting(&mut self) {
        let why = if self.dialogs.confirm.is_some() {
            "a question is open in Gear Comp's window: list_ui shows its buttons, answer it with click_ui, then call this tool again"
        } else {
            "a scene is being opened: call this tool again once it is loaded"
        };
        let python_ok = self.assistant.prefs.python;
        let mut run = |c: &assistant::Call| -> Result<serde_json::Value, String> {
            match c.name.as_str() {
                "list_ui" => Ok(serde_json::json!({"on_screen": guide_ui::visible(), "last_click": guide_ui::last_click(), "waiting": why})),
                "click_ui" => {
                    let path = c.args.get("ui").and_then(serde_json::Value::as_str).unwrap_or_default();
                    guide_ui::ask_click(path, python_ok)?;
                    Ok(serde_json::json!({"ok": true, "note": "clicking; the outcome shows in list_ui “last_click”"}))
                }
                _ => Err(why.to_string()),
            }
        };
        self.assistant.serve_bridge(&mut run);
        self.assistant.serve_live(&mut run);
    }

    /// Runs the tools the assistant asked for; before its first change of a conversation, a
    /// copy of the scene signed ADM in the Agent folder (once, not at every action).
    fn assistant_run(&mut self) {
        // a scene being opened (or the save question before it): the assistant's tools wait for
        // it; external agents still see the screen and may answer the question
        if self.opening.is_some() || self.agent_open.is_some() || self.dialogs.confirm.is_some() {
            self.serve_while_waiting();
            return;
        }
        let catalog = crate::graph_ui::agent_catalog(&self.engine);
        let mut open_req: Option<PathBuf> = None;
        // click_ui on what runs Python: only with the Assistant menu's box ticked
        let python_ok = self.assistant.prefs.python;
        let mut infos = Vec::new();
        // playback state for the `playback` tool (the order is applied after the tools ran)
        let play_state = serde_json::json!({
            "playing": self.timeline.playing,
            "measured_fps": (self.timeline.measured_fps() * 10.0).round() / 10.0,
            "buffering": self.timeline.buffering,
            "fps": self.engine.graph.fps,
        });
        // Pending menu actions run in order, before a save or at the end of the turn.
        let mut turn = ToolActions::default();
        let render_state = self.render_status_json();
        // script_editor: what the editor holds now, and the code agents put in it (in order)
        let script_view = self.scripts.editor_json();
        // the open scenes (tabs): a call's `scene` argument may name another one than the active
        let mut scene_list = self.scene_entries();
        let mut run_one = |app: &mut App, c: &assistant::Call| {
            if open_req.is_some() || app.agent_open.is_some() || app.opening.is_some() || app.dialogs.confirm.is_some() {
                return Err("A scene is being opened: call this tool again once it is loaded.".to_string());
            }
            // the open scene the call names, and its tab's number when it is not the active one
            let named = match c.args.get("scene").filter(|v| !v.is_null()) {
                None => None,
                Some(q) => match scene_tabs::find_scene(q, &scene_list) {
                    Some(k) => Some(k),
                    None => return Err(format!("no open scene {q} (scene_tabs lists them)")),
                },
            };
            let active_scene = app.scenes.active;
            let target = app.tool_scene(named.unwrap_or(active_scene));
            if c.name == "farm_submit" {
                // A tool after a save may already have changed the graph again.
                app.catch_up_snapshot();
                scene_list = app.scene_entries();
            }
            if c.name == "save_scene" {
                // A batch decides whether to execute its next call from this
                // result. It needs the actual write, including any error.
                let result = app.save_for_call(&c.args, target, &mut turn);
                scene_list = app.scene_entries();
                return result;
            }
            match c.name.as_str() {
                "panel" => return app.panel_for_call(&c.args),
                "list_ui" => {
                    let mut v = app.panels_json();
                    v["on_screen"] = serde_json::json!(guide_ui::visible());
                    v["last_click"] = serde_json::json!(guide_ui::last_click());
                    return Ok(v);
                }
                _ => {}
            }
            let path = &app.graph_path;
            // the user's selection in the graph (the active node counts as selected when nothing else is)
            let sel_active = app.graph_ui.selected.filter(|&i| app.engine.graph.get(i).is_some());
            let mut sel = Vec::new();
            if matches!(c.name.as_str(), "selected_nodes" | "scene_overview") {
                sel.extend(app.graph_ui.selection.iter().copied().filter(|&i| app.engine.graph.get(i).is_some()));
                sel.sort_unstable();
                if sel.is_empty() {
                    sel.extend(sel_active);
                }
            }
            let engine = &mut app.engine;
            let scenes = &mut app.scenes;
            let (review, compare, exposure, prefs, v2d) = (&mut app.review, &mut app.compare, &mut app.exposure, &mut app.prefs, &mut app.v2d);
            let (view3d, view3d_keep) = (&mut app.view3d, &mut app.view3d_keep);
            let selected = app.graph_ui.selected;
            // matte_track and matte_status: the Matte panel's runs, computed by the window
            let (matte, tl_range) = (&mut app.matte, app.tl_range);
            if c.name == "scene_tabs" {
                return match c.args.get("action").and_then(serde_json::Value::as_str).unwrap_or("list") {
                    "list" => Ok(scene_tabs::scenes_json(&scene_list, active_scene)),
                    "switch" => {
                        let k = named.ok_or("missing argument “scene” (an index or a name from scene_tabs list)")?;
                        turn.win_req.push(WinReq::Switch(scenes.tabs[k].id));
                        Ok(serde_json::json!({"ok": true, "showing": scene_list[k].name, "note": "shown once this turn's tools have run"}))
                    }
                    "new" => {
                        turn.win_req.push(WinReq::NewTab);
                        Ok(serde_json::json!({"ok": true, "note": "a new tab with an empty scene, shown once this turn's tools have run"}))
                    }
                    "close" => {
                        let k = named.unwrap_or(active_scene);
                        turn.win_req.push(WinReq::CloseTab(scenes.tabs[k].id));
                        let note = if scene_list[k].modified { "it has unsaved changes: the user is asked whether to save them and may cancel (check with scene_tabs list)" } else { "closed once this turn's tools have run" };
                        Ok(serde_json::json!({"ok": true, "closing": scene_list[k].name, "note": note}))
                    }
                    other => Err(format!("unknown action “{other}” (list, switch, new, close)")),
                };
            }
            if let Some(k) = named.filter(|&k| k != active_scene) {
                match c.name.as_str() {
                    // the window's tools that do not depend on the scene
                    "list_scenes" | "matte_status" => {}
                    "render" if !matches!(c.args.get("action").and_then(serde_json::Value::as_str), Some("start")) => {}
                    "history" => {
                        let steps = c.args.get("steps").and_then(serde_json::Value::as_u64).unwrap_or(1).clamp(1, 300) as usize;
                        let (u, r) = scenes.tabs[k].state.as_ref().map_or((0, 0), |st| (st.undo.len(), st.redo.len()));
                        return match c.args.get("action").and_then(serde_json::Value::as_str).unwrap_or("status") {
                            "status" => Ok(serde_json::json!({"undo_steps": u, "redo_steps": r})),
                            "undo" if u == 0 => Err("nothing to undo".into()),
                            "redo" if r == 0 => Err("nothing to redo".into()),
                            "undo" => {
                                turn.win_req.push(WinReq::InScene(target, Box::new(WinReq::Undo(steps))));
                                Ok(serde_json::json!({"ok": true, "undone": steps.min(u), "note": "applied once this turn's tools have run"}))
                            }
                            "redo" => {
                                turn.win_req.push(WinReq::InScene(target, Box::new(WinReq::Redo(steps))));
                                Ok(serde_json::json!({"ok": true, "redone": steps.min(r), "note": "applied once this turn's tools have run"}))
                            }
                            other => Err(format!("unknown action “{other}” (undo, redo, status)")),
                        };
                    }
                    // what works on the scene shown (selection, viewer, highlights, window actions)
                    "new_scene" | "open_scene" | "selected_nodes" | "select_nodes" | "playback" | "viewer_settings" | "script_editor" | "click_ui" | "render" | "highlight_nodes" | "highlight_ui" | "start_tour" | "clear_highlights" | "run_python" | "matte_track" => {
                        return Err(format!("{} acts on the scene shown: show “{}” first (scene_tabs switch)", c.name, scene_list[k].name));
                    }
                    // the render machine reads the file: what is not saved would not be rendered
                    "farm_submit" if scene_list[k].modified => return Err(format!("“{}” has unsaved changes: save it first (save_scene), a render machine renders the scene's file", scene_list[k].name)),
                    _ => return App::stored_call(engine, scenes, k, &catalog, &c.name, &c.args, c.script),
                }
            }
            match c.name.as_str() {
                "farm_submit" if scene_list[active_scene].modified => {
                    return Err("the scene has unsaved changes: save it first (save_scene), a render machine renders the scene's file".into());
                }
                "new_scene" => {
                    turn.win_req.push(WinReq::New);
                    return Ok(serde_json::json!({"ok": true, "note": "a new empty scene; if the scene has unsaved changes the user is asked first and may cancel (check with scene_overview)"}));
                }
                "history" => {
                    let steps = c.args.get("steps").and_then(serde_json::Value::as_u64).unwrap_or(1).clamp(1, 300) as usize;
                    let (u, r) = (app.undo.len(), app.redo.len());
                    return match c.args.get("action").and_then(serde_json::Value::as_str).unwrap_or("status") {
                        "status" => Ok(serde_json::json!({"undo_steps": u, "redo_steps": r})),
                        "undo" if u == 0 => Err("nothing to undo".into()),
                        "redo" if r == 0 => Err("nothing to redo".into()),
                        "undo" => {
                            turn.win_req.push(WinReq::InScene(target, Box::new(WinReq::Undo(steps))));
                            Ok(serde_json::json!({"ok": true, "undone": steps.min(u), "note": "applied once this turn's tools have run; the changes made just before count as one step"}))
                        }
                        "redo" => {
                            turn.win_req.push(WinReq::InScene(target, Box::new(WinReq::Redo(steps))));
                            Ok(serde_json::json!({"ok": true, "redone": steps.min(r), "note": "applied once this turn's tools have run"}))
                        }
                        other => Err(format!("unknown action “{other}” (undo, redo, status)")),
                    };
                }
                "render" => {
                    return match c.args.get("action").and_then(serde_json::Value::as_str).unwrap_or("status") {
                        "status" => Ok(render_state.clone()),
                        "start" => {
                            let bg = c.args.get("background").and_then(serde_json::Value::as_bool).unwrap_or(false);
                            let id = c.args.get("id").and_then(serde_json::Value::as_u64).map(|v| v as usize);
                            let is_write = |i: usize| matches!(engine.graph.get(i).map(|n| &n.kind), Some(adam_engine::NodeKind::Write { .. }));
                            match id {
                                Some(i) if !is_write(i) => Err(format!("node {i} is not a Write (find_nodes type Write lists them)")),
                                None if !bg => Err("missing argument “id” (the Write to render; only a background render can take every Write)".into()),
                                None if !engine.graph.ids().any(is_write) => Err("no Write node in the scene".into()),
                                _ if !bg && render_state["window"]["running"].as_bool() == Some(true) => Err("a render already runs in the window".into()),
                                _ => {
                                    // an agent's render is checked here and again when it starts (`start_agent_render`); a script's is not
                                    if !c.script {
                                        render_guard::agent_render_plan(engine, id)?;
                                    }
                                    turn.win_req.push(WinReq::Render(id, bg, !c.script));
                                    Ok(serde_json::json!({"ok": true, "background": bg, "note": if bg { "queued in the background (the Renders panel; follow it with render status)" } else { "rendering in the window: the interface waits until it ends (Esc cancels)" }}))
                                }
                            }
                        }
                        "cancel" => {
                            let job = c.args.get("job").and_then(serde_json::Value::as_u64).ok_or("missing argument “job” (a background render, from render status)")?;
                            turn.win_req.push(WinReq::Cancel(job));
                            Ok(serde_json::json!({"ok": true}))
                        }
                        other => Err(format!("unknown action “{other}” (start, status, cancel)")),
                    };
                }
                "list_scenes" => {
                    let mut v = list_scenes(&c.args, path.as_deref(), &prefs.recent);
                    v["open"] = scene_tabs::scenes_json(&scene_list, active_scene)["scenes"].clone();
                    return Ok(v);
                }

                "open_scene" => {
                    let p = scene_to_open(&c.args, path.as_deref())?;
                    open_req = Some(p.clone());
                    return Ok(serde_json::json!({"ok": true, "opening": p, "note": "loading; if the user cancels the save question, the current scene stays"}));
                }
                "matte_status" => return Ok(matte.status_json(engine)),
                "viewer_settings" => return viewer_settings(&c.args, review, compare, exposure, prefs, engine, selected, (&mut *view3d, &mut *view3d_keep), v2d),
                "playback" => {
                    let action = c.args.get("action").and_then(serde_json::Value::as_str).unwrap_or("status");
                    let dir = match action {
                        "play" => Some(1),
                        "reverse" => Some(-1),
                        "stop" => Some(0),
                        "status" => None,
                        other => return Err(format!("unknown action “{other}” (play, reverse, stop, status)")),
                    };
                    turn.play_req = dir.or(turn.play_req);
                    let mut out = play_state.clone();
                    out["frame"] = serde_json::json!(engine.graph.frame);
                    if let Some(d) = dir {
                        out["asked"] = serde_json::json!(d);
                    }
                    return Ok(out);
                }
                "selected_nodes" => {
                    let nodes: Vec<serde_json::Value> = sel
                        .iter()
                        .filter_map(|&i| {
                            let n = engine.graph.get(i)?;
                            Some(serde_json::json!({"id": i, "name": n.name, "type": adam_engine::agent::node_type(n), "disabled": n.disabled}))
                        })
                        .collect();
                    return Ok(serde_json::json!({"count": nodes.len(), "active": sel_active, "selected": nodes}));
                }
                "select_nodes" => {
                    let ids: Vec<usize> = c.args.get("ids").and_then(serde_json::Value::as_array).map(|a| a.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect()).unwrap_or_default();
                    if ids.is_empty() {
                        return Err("missing argument “ids” (node ids, see scene_overview)".into());
                    }
                    if let Some(bad) = ids.iter().find(|&&i| engine.graph.get(i).is_none()) {
                        return Err(format!("no node {bad}"));
                    }
                    let names: Vec<String> = ids.iter().filter_map(|&i| engine.graph.get(i).map(|n| n.name.clone())).collect();
                    turn.select_req = Some(ids);
                    return Ok(serde_json::json!({"ok": true, "selected": names, "note": "the first is active: its settings show in the Properties panel"}));
                }
                "script_editor" => {
                    let Some(code) = c.args.get("code") else { return Ok(script_view.clone()) };
                    let code = code.as_str().ok_or("“code” must be a string (the Python code)")?;
                    if code.len() > script_host::EDITOR_CODE_MAX {
                        return Err(format!("code longer than {} MB", script_host::EDITOR_CODE_MAX >> 20));
                    }
                    let append = match c.args.get("mode").and_then(serde_json::Value::as_str).unwrap_or("replace") {
                        "replace" => false,
                        "append" => true,
                        other => return Err(format!("unknown mode “{other}” (replace, append)")),
                    };
                    turn.script_req.push((code.to_string(), append));
                    return Ok(serde_json::json!({
                        "ok": true,
                        "lines": code.lines().count(),
                        "note": "in the Script Editor, shown, not run: the user reads it and runs it (▶ Run); run_python runs code yourself once the user allows it. The user's previous code is one click away (Restore previous code)",
                    }));
                }
                "click_ui" => {
                    let path = c.args.get("ui").and_then(serde_json::Value::as_str).unwrap_or_default();
                    guide_ui::ask_click(path, python_ok)?;
                    return Ok(serde_json::json!({"ok": true, "note": "clicking (a menu opens, then its entry is clicked); the outcome shows in list_ui “last_click”"}));
                }
                _ => {}
            }
            // (a Python script's calls are the user's own: no copy for them)
            if !app.assistant.saved && !c.script && assistant::changes_scene(&c.name) {
                app.assistant.saved = true;
                match path {
                    Some(p) => match adam_engine::agent::save_agent_copy(&engine.graph, p, "before_agent") {
                        Ok(f) => infos.push(fill(t("Scene saved before the assistant's changes: {}"), &[&f.display()])),
                        Err(e) => infos.push(fill(t("Copy before changes impossible: {}"), &[&e])),
                    },
                    None => infos.push(t("Scene never saved: no copy before changes (Ctrl+Z still undoes them).").to_string()),
                }
            }
            // (after the copy: its run changes the Matte node's objects and files)
            if c.name == "matte_track" {
                return matte.tool_track(engine, &c.args, tl_range);
            }
            let mut r = adam_engine::agent::call(engine, &catalog, &c.name, &c.args);
            if c.name == "scene_overview" {
                if let Ok(v) = &mut r {
                    v["selected"] = serde_json::json!(sel);
                    v["active"] = serde_json::json!(sel_active);
                }
            }
            turn.reverted |= c.name == "revert" && r.is_ok();
            r
        };
        // a batch: each of its calls through the same dispatcher (window-only tools, gates)
        let mut run = |app: &mut App, c: &assistant::Call| {
            if c.name != "batch" {
                return run_one(app, c);
            }
            adam_engine::agent_robust::batch(&c.args, |name, args| {
                run_one(app, &assistant::Call { id: String::new(), name: name.to_string(), args: args.clone(), script: c.script })
            })
        };
        let panel: fn(&mut App) -> &mut assistant::Assistant = |a| &mut a.assistant;
        assistant::Assistant::run_pending_on(self, panel, &mut run);
        assistant::Assistant::serve_bridge_on(self, panel, &mut run);
        assistant::Assistant::serve_live_on(self, panel, &mut run);
        script_host::Scripts::serve_calls(self, |a| (&mut a.scripts, &mut a.assistant), run);
        self.finish_tool_actions(&mut turn);
        if let Some(p) = open_req {
            self.agent_open = Some(p);
            // a new scene: its first change gets its own copy before
            self.assistant.saved = false;
        }
        // (a filmed take: the copy is made, its path not shown)
        if !self.assistant.clean {
            for i in infos {
                self.assistant.lines.insert(self.assistant.lines.len().saturating_sub(1), assistant::Line::Info(i));
            }
        }
        self.graph_ui.viewed = self.engine.graph.viewed();
    }

    /// A File / Edit / Render action an agent asked for, once its turn's tools have run.
    fn finish_tool_actions(&mut self, pending: &mut ToolActions) {
        let ToolActions { play_req, select_req, script_req, reverted, win_req } = std::mem::take(pending);
        // a reverted graph: the curves editor reads it again, the selection keeps existing nodes
        if reverted {
            crate::anim_ui::invalidate();
            let g = &self.engine.graph;
            self.graph_ui.selection.retain(|&i| g.get(i).is_some());
            self.graph_ui.selected = self.graph_ui.selected.filter(|&i| g.get(i).is_some());
        }
        if let Some(d) = play_req {
            self.timeline.play(d);
        }
        if !script_req.is_empty() {
            for (code, append) in script_req {
                self.scripts.agent_write(&code, append);
            }
            self.show_tab(Tab::ScriptEditor);
        }
        if let Some(ids) = select_req {
            self.graph_ui.focus_node(ids[0]);
            self.graph_ui.selection.extend(ids);
        }
        for r in win_req {
            // A save/discard question belongs to the scene that opened it.
            if self.dialogs.confirm.is_some() || self.opening.is_some() || self.agent_open.is_some() {
                break;
            }
            self.apply_win_req(r);
        }
    }

    // An earlier tab action can move, close or replace the named scene.
    // Even the current one needs an identity, not just an index.
    fn tool_scene(&self, k: usize) -> (u32, u64) {
        let tab = &self.scenes.tabs[k];
        (tab.id, tab.state.as_ref().map_or(self.engine.scene_session, |s| s.scene_session))
    }

    fn tool_tab(&self, target: (u32, u64)) -> Option<usize> {
        (0..self.scenes.tabs.len()).find(|&k| self.tool_scene(k) == target)
    }

    fn save_for_call(&mut self, args: &serde_json::Value, target: (u32, u64), pending: &mut ToolActions) -> Result<serde_json::Value, String> {
        self.finish_tool_actions(pending);
        if self.dialogs.confirm.is_some() || self.agent_open.is_some() || self.opening.is_some() {
            return Err("finish opening or closing the scene before saving".into());
        }
        let k = self.tool_tab(target).ok_or("the scene to save is no longer open")?;
        let current = match &self.scenes.tabs[k].state {
            Some(st) => st.graph_path.clone(),
            None => self.graph_path.clone(),
        };
        win_save(args, current.as_deref(), |path| {
            let back = self.scenes.active;
            self.activate_scene(k)?;
            let result = if self.write_scene(path, args["mode"] == "new_version") { Ok(()) } else { Err(self.message.clone()) };
            if let Err(e) = self.activate_scene(back) {
                self.message = e;
            }
            result
        })
    }

    fn apply_win_req(&mut self, r: WinReq) {
        let tab_index = |app: &App, id: u32| app.scenes.tabs.iter().position(|t| t.id == id);
        match r {
            WinReq::New => {
                self.catch_up_snapshot();
                if self.opens_in_new_tab() {
                    match self.open_new_tab() {
                        Ok(()) => self.message = t("New scene").into(),
                        Err(e) => self.message = e,
                    }
                } else if self.modified() {
                    self.dialogs.confirm = Some(menus::Pending::New);
                } else {
                    self.new_scene();
                }
                self.assistant.saved = false;
            }
            WinReq::Undo(n) | WinReq::Redo(n) => {
                // the tools' changes of this turn are a step of their own first
                self.catch_up_snapshot();
                for _ in 0..n {
                    if matches!(r, WinReq::Undo(_)) {
                        self.undo_step();
                    } else {
                        self.redo_step();
                    }
                }
                let g = &self.engine.graph;
                self.graph_ui.selection.retain(|&i| g.get(i).is_some());
                self.graph_ui.selected = self.graph_ui.selected.filter(|&i| g.get(i).is_some());
            }
            WinReq::Render(id, bg, true) => self.agent_render = Some((id, bg)),
            WinReq::Render(Some(id), false, false) => self.render_request = Some(id),
            WinReq::Render(id, _, false) => self.bg_render_request = Some(id.into_iter().collect()),
            WinReq::Cancel(job) => self.render_queue.cancel(job),
            // another open scene's undo or redo: shown for the action, then the scene shown before
            WinReq::InScene(target, inner) => {
                let back = self.scenes.active_id();
                let Some(k) = self.tool_tab(target) else { return };
                if let Err(e) = self.activate_scene(k) {
                    self.message = e;
                    return;
                }
                self.apply_win_req(*inner);
                if let Some(b) = tab_index(self, back) {
                    if let Err(e) = self.activate_scene(b) {
                        self.message = e;
                    }
                }
            }
            WinReq::Switch(id) => {
                if let Some(k) = tab_index(self, id) {
                    if let Err(e) = self.activate_scene(k) {
                        self.message = e;
                    }
                }
            }
            WinReq::NewTab => match self.open_new_tab() {
                Ok(()) => self.message = t("New scene").into(),
                Err(e) => self.message = e,
            },
            WinReq::CloseTab(id) => {
                let Some(k) = tab_index(self, id) else { return };
                if let Err(e) = self.activate_scene(k) {
                    self.message = e;
                    return;
                }
                // the save question when it has changes, as Ctrl+W
                self.catch_up_snapshot();
                if self.modified() {
                    self.dialogs.confirm = Some(menus::Pending::CloseScene);
                } else {
                    self.close_active_scene();
                }
            }
        }
    }

    /// The assistant's highlight or guided tour: a small window (text, Previous / Next, Close);
    /// a step with a setting selects its node and frames that setting in the panel.
    fn guide_window(&mut self, ctx: &egui::Context) {
        let Some(g) = self.engine.guide.as_mut() else {
            ctx.data_mut(|d| d.remove_temp::<(String, bool)>(egui::Id::new(GUIDE_PARAM)));
            return;
        };
        if g.rev != self.guide_seen {
            self.guide_seen = g.rev;
            if let Some(&first) = g.current().filter(|s| !s.param.is_empty()).and_then(|s| s.nodes.first()) {
                self.graph_ui.selected = Some(first);
                self.graph_ui.selection = [first].into_iter().collect();
                self.guide_scroll = 4;
            }
        }
        let param = g.current().filter(|s| !s.param.is_empty() && s.nodes.first().copied() == self.graph_ui.selected).map(|s| s.param.clone());
        match param {
            Some(p) => ctx.data_mut(|d| {
                d.insert_temp(egui::Id::new(GUIDE_PARAM), (p, self.guide_scroll > 0));
            }),
            None => {
                ctx.data_mut(|d| d.remove_temp::<(String, bool)>(egui::Id::new(GUIDE_PARAM)));
            }
        }
        self.guide_scroll = self.guide_scroll.saturating_sub(1);
        // the detached windows are drawn with this one: keep it drawing while a guide is shown
        ctx.request_repaint_after(std::time::Duration::from_millis(100));
        if let Some(u) = g.current().map(|s| s.ui.as_str()).filter(|u| !u.is_empty()) {
            guide_ui::paint(ctx, u);
        }
        let (n, k) = (g.steps.len(), g.step);
        let title = if g.title.is_empty() { t("Assistant").to_string() } else { g.title.clone() };
        let text = g.current().map(|s| s.text.clone()).unwrap_or_default();
        let (mut go, mut close) = (None, false);
        // next to the element the step shows (the eye is already there), otherwise at the bottom
        // right of what is on screen
        let vis = guide_ui::visible_rect(ctx);
        let near = g.current().filter(|s| !s.ui.is_empty()).and_then(|s| guide_ui::locate(&s.ui)).filter(|(v, _, _)| *v == egui::ViewportId::ROOT).map(|(_, r, _)| r);
        let (pivot, at) = match near {
            // beside it, never under: a menu drops down under its name and its entries
            Some(r) => {
                let (x, y) = if r.top() < vis.top() + 40.0 { (r.left() + 280.0, r.bottom() + 16.0) } else { (r.right() + 24.0, r.top()) };
                let x = if x + 350.0 > vis.right() { r.left() - 364.0 } else { x };
                (egui::Align2::LEFT_TOP, egui::pos2(x.min(vis.right() - 360.0).max(vis.left() + 8.0), y.min(vis.bottom() - 170.0).max(vis.top() + 8.0)))
            }
            None => (egui::Align2::RIGHT_BOTTOM, vis.right_bottom() - egui::vec2(24.0, 70.0)),
        };
        // the guide's orange, deeper on a light window (the light one is 2:1 on white)
        let guide_orange = if crate::gear_theme::look().dark { egui::Color32::from_rgb(255, 170, 60) } else { egui::Color32::from_rgb(160, 92, 0) };
        egui::Window::new(egui::RichText::new(title).color(guide_orange))
            .id(egui::Id::new("adam_guide"))
            // above the panels and a floating viewer, like a menu
            .order(egui::Order::Foreground)
            .pivot(pivot)
            .fixed_pos(at)
            .collapsible(false)
            .resizable(false)
            .default_width(340.0)
            .show(ctx, |ui| {
                ui.set_max_width(340.0);
                if n > 1 {
                    ui.weak(fill(t("Step {} / {}"), &[&(k + 1), &n]));
                }
                if !text.is_empty() {
                    ui.label(&text);
                }
                ui.separator();
                ui.horizontal(|ui| {
                    if n > 1 {
                        if crate::guide_ui::button_enabled(ui, k > 0, "◀ Previous").clicked() {
                            go = Some(k - 1);
                        }
                        if k + 1 < n {
                            if crate::guide_ui::button(ui, "Next ▶").clicked() {
                                go = Some(k + 1);
                            }
                        } else if crate::guide_ui::button(ui, "Done").clicked() {
                            close = true;
                        }
                    }
                    if crate::guide_ui::button(ui, "Close").clicked() {
                        close = true;
                    }
                });
            });
        if let Some(k) = go {
            g.go(k);
        }
        if close {
            self.engine.guide = None;
        } else {
            let rev = self.engine.guide.as_ref().map_or(0, |g| g.rev);
            guide_ui::spotlight(ctx, ctx.memory(|m| m.area_rect(egui::Id::new("adam_guide"))), rev);
        }
    }

    fn curves_tab(&mut self, ui: &mut egui::Ui) {
        let mut nodes: Vec<usize> = self.graph_ui.selection.iter().copied().collect();
        nodes.sort_unstable();
        if nodes.is_empty() {
            nodes.extend(self.graph_ui.selected);
        }
        let range = self.tl_range.unwrap_or(self.engine.graph.anim_range.unwrap_or((1, 100)));
        let frame = self.engine.graph.frame;
        if let Some(f) = self.curves.ui(ui, &mut self.engine, &nodes, frame, range) {
            self.goto_frame(f.clamp(range.0, range.1));
        }
        // a paste or a cut (events, no key reported): one step of the history
        if std::mem::take(&mut self.curves.acted) {
            self.graph_ui.acted = true;
        }
    }

    fn dopesheet_tab(&mut self, ui: &mut egui::Ui) {
        let mut selection: Vec<usize> = self.graph_ui.selection.iter().copied().collect();
        if let Some(s) = self.graph_ui.selected.filter(|s| !selection.contains(s)) {
            selection.push(s);
        }
        let range = self.tl_range.unwrap_or(self.engine.graph.anim_range.unwrap_or((1, 100)));
        let frame = self.engine.graph.frame;
        // each sequence or clip Read's frames, before its frame offset (its bar)
        let ids: Vec<usize> = self.engine.graph.ids().filter(|&i| matches!(self.engine.graph.get(i).map(|n| &n.kind), Some(NodeKind::Read { .. }))).collect();
        let reads: std::collections::HashMap<usize, (i32, i32)> = ids.into_iter().filter_map(|i| self.engine.read_range(i).map(|r| (i, r))).collect();
        let out = self.dopesheet.ui(ui, &mut self.engine.graph, &reads, &selection, frame, range);
        if let Some(f) = out.goto {
            self.goto_frame(f.clamp(range.0, range.1));
        }
        if let Some(id) = out.select {
            self.graph_ui.selected = Some(id);
            self.graph_ui.selection = std::iter::once(id).collect();
        }
        if std::mem::take(&mut self.dopesheet.acted) {
            self.graph_ui.acted = true;
        }
    }

    /// Alt+D anywhere but over the Node Graph (where it makes linked copies): the Dope Sheet.
    fn handle_dopesheet_keys(&mut self, ctx: &egui::Context) {
        let over_graph = std::mem::take(&mut self.graph_ui.pointer_over);
        if !over_graph && crate::dopesheet::handle_open_key(ctx) {
            self.show_tab(Tab::DopeSheet);
        }
    }

    fn props_tab(&mut self, ui: &mut egui::Ui) {
        trace("panel");
        // the open panels (panels.rs): the selected node's settings only while its panel is open
        let shown = if self.panels_header(ui) { self.graph_ui.selected } else { None };
        // Adam Corpo: node of a shot locked by someone else → banner, read-only panel
        let owner = self.graph_ui.selected.and_then(|s| self.graph_ui.locked.get(&s).cloned());
        #[cfg(feature = "corpo")]
        if let Some(o) = &owner {
            self.corpo_banner(ui, o);
        }
        crate::links_ui::banner(ui, &mut self.engine, &mut self.graph_ui);
        crate::cornerpin_ui::init_selected(&mut self.engine.graph, &self.engine.sources, self.graph_ui.selected);
        crate::planar_ui::init_selected(&mut self.engine.graph, &self.engine.sources, self.graph_ui.selected);
        // animation: knob discovery (invisible pass) then keys set after the panel
        let probe = crate::anim_ui::begin(&mut self.engine.graph, shown);
        egui::ScrollArea::vertical().auto_shrink([false, false]).show_gutter(ui, |ui| {
            let right = ui.max_rect().right();
            ui.data_mut(|d| d.insert_temp(egui::Id::new(PANEL_RIGHT), right));
            ui.add_enabled_ui(owner.is_none(), |ui| {
                if probe {
                    ui.set_invisible();
                }
                // Gear: the whole node in one `surface` block, a 5 px stripe of the node's colour on
                // its left, its sections apart by rules (sections.rs), the "Bold" note last
                let colour = shown.and_then(|s| self.engine.graph.get(s)).map(|n| n.color.map(|c| egui::Color32::from_rgb(c[0], c[1], c[2])).unwrap_or_else(|| graph_ui::kind_color(&n.kind)));
                match colour {
                    Some(colour) => crate::sections::node_block(ui, colour, |ui| {
                        // the knob rows stop at the block's inner edge
                        let inner = ui.max_rect().right();
                        ui.data_mut(|d| d.insert_temp(egui::Id::new(PANEL_RIGHT), inner));
                        self.properties(ui, shown);
                        crate::sections::rule(ui);
                        ui.add_space(8.0);
                        ui.label(egui::RichText::new(t("Bold: settings changed from their default value.")).size(11.5).color(crate::gear_theme::look().pal.ink_faint));
                    }),
                    None => self.properties(ui, shown),
                }
            });
        });
        ui.data_mut(|d| d.remove_temp::<f32>(egui::Id::new(PANEL_RIGHT)));
        crate::anim_ui::end(&mut self.engine.graph);
        if let Some(e) = crate::anim_ui::take_paste_error() {
            self.graph_ui.notice = Some(crate::i18n::t_dyn(&e));
        }
        // a knob's arrows: to its previous / next key
        if let Some(f) = crate::anim_ui::take_goto() {
            self.goto_frame(f);
        }
        if probe {
            ui.ctx().request_repaint();
        }
    }

    /// The reduced readback of the viewed image (histogram and scopes): redone when it changed.
    fn update_readback(&mut self, ui: &egui::Ui) {
        let d = histogram::Display { mode: self.display_mode, exposure: self.exposure, ocio: self.ocio.as_ref(), display: &self.ocio_display, view: &self.ocio_view };
        let viewed = self.engine.graph.viewed();
        // paused during playback and during a brush stroke (its computation blocked the frame:
        // regular stutters); updated on release
        let painting = self.brush.on && self.brush.stroking && (ui.ctx().input(|i| i.pointer.primary_down()) || TEST_STROKE.load(std::sync::atomic::Ordering::Relaxed));
        let caching = self.caching_pending() || self.fine.working();
        self.readback.update(&mut self.engine, viewed, &d, self.timeline.playing != 0 || painting || caching);
    }

    fn hist_tab(&mut self, ui: &mut egui::Ui) {
        trace("histogram");
        self.update_readback(ui);
        self.histogram.update(&self.readback);
        trace("histogram: updated");
        self.histogram.draw(ui);
    }

    /// Scopes: waveform, RGB parade, vectorscope (counted on the card from the viewer's tiles).
    fn scopes_tab(&mut self, ui: &mut egui::Ui) {
        let has_image = self.engine.graph.viewed().is_some();
        self.scopes.ui(ui, has_image);
    }

    /// Window layout: saved (%APPDATA%\GearComp\layout.ron) as soon as it changes.
    fn save_layout(&mut self, ctx: &egui::Context) {
        let now = ctx.input(|i| i.time);
        if now - self.dock_check_at < 1.0 {
            return;
        }
        self.dock_check_at = now;
        // the timeline out for a single image: the layout is kept with it
        if self.timeline_hidden.is_some() {
            return;
        }
        if let Ok(s) = ron::to_string(&self.current_workspace(&self.workspace)) {
            if s != self.dock_saved {
                if let Some(p) = layout_path() {
                    let _ = prefs::write_atomic(&p, &s);
                }
                self.dock_saved = s;
            }
        }
    }

    /// Detached windows: each one is a real Windows window, free (2nd screen); closing it
    /// puts it back into Gear Comp. A tab taken out of Gear Comp (egui_dock floating window) becomes a
    /// Windows window as soon as the mouse is released, where it was dropped. `frozen`: drawn
    /// but not usable (a loading or render screen holds Gear Comp's window).
    fn detached_windows(&mut self, ctx: &egui::Context, frozen: bool) {
        // GEAR_COMP_DETACH=graph|properties|histogram|viewer: detached window at startup (tests)
        if let Ok(name) = std::env::var("GEAR_COMP_DETACH") {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| self.detach_request = Tab::ALL.into_iter().find(|t| format!("{t:?}").eq_ignore_ascii_case(&name)));
        }
        // GEAR_COMP_CHANGES: writes each node's changes (hover tooltip) at startup (tests)
        if std::env::var_os("GEAR_COMP_CHANGES").is_some() {
            static ONCE_CH: std::sync::Once = std::sync::Once::new();
            ONCE_CH.call_once(|| {
                for id in self.engine.graph.ids().collect::<Vec<_>>() {
                    let name = self.engine.graph.get(id).map(|n| n.name.clone()).unwrap_or_default();
                    note!("CHANGES {name}: {:?}", graph_ui::node_changes(&self.engine, id));
                }
            });
        }
        // GEAR_COMP_SNAP: snaps the whole graph to the grid at startup (tests)
        if std::env::var_os("GEAR_COMP_SNAP").is_some() {
            static ONCE_SN: std::sync::Once = std::sync::Once::new();
            ONCE_SN.call_once(|| self.graph_ui.cmd = Some(graph_ui::GraphCmd::SnapGrid(true)));
        }
        // GEAR_COMP_WORKSPACE=<name>: workspace forced at startup (tests)
        if let Ok(name) = std::env::var("GEAR_COMP_WORKSPACE") {
            static ONCE_WS: std::sync::Once = std::sync::Once::new();
            ONCE_WS.call_once(|| self.apply_workspace(&name));
        }
        let origin = ctx.input(|i| i.viewport().inner_rect.map(|r| r.min).unwrap_or(egui::Pos2::ZERO));
        // position of a new window: always over Gear Comp (never outside the visible screens,
        // which happened with two screens of different scales or over remote desktop)
        let main = ctx.input(|i| i.viewport().inner_rect).unwrap_or(egui::Rect::from_min_size(origin, egui::vec2(1600.0, 900.0)));
        let over_main = |k: usize, w: f32, h: f32| -> [f32; 4] {
            let w = w.min(main.width() * 0.9).max(400.0);
            let h = h.min(main.height() * 0.9).max(300.0);
            let c = main.center() + egui::vec2(30.0, 30.0) * k as f32;
            [c.x - w * 0.5, c.y - h * 0.5, w, h]
        };
        if let Some(tab) = self.detach_request.take() {
            if let Some(path) = self.dock.find_tab(&tab) {
                self.dock.remove_tab(path);
            }
            // a panel of a group window gets a window of its own
            if self.detached.iter().any(|d| d.has(tab) && d.tabs().len() > 1) {
                self.undetach(tab);
            }
            if !self.detached.iter().any(|d| d.has(tab)) {
                self.detached.push(Detached::new(tab, over_main(0, 1100.0, 750.0)));
            }
            self.gather_windows.push(tab);
        }
        // tabs dropped outside the dock: as Windows windows, at their position
        if !ctx.input(|i| i.pointer.any_down()) {
            let floating: Vec<(egui_dock::SurfaceIndex, egui::Rect, Vec<Tab>)> = self
                .dock
                .iter_surfaces_indexed()
                .filter_map(|(si, s)| match s {
                    egui_dock::Surface::Window(tree, ws) => Some((si, ws.rect(), tree.tabs().copied().collect())),
                    _ => None,
                })
                .collect();
            for (si, r, tabs) in floating {
                self.dock.remove_surface(si);
                for (k, tab) in tabs.into_iter().enumerate() {
                    if self.detached.iter().any(|d| d.has(tab)) {
                        continue;
                    }
                    // where the tab was dropped, brought back into Gear Comp's window if it goes outside
                    let o = r.min + origin.to_vec2() + egui::vec2(30.0, 30.0) * k as f32;
                    let (w, h) = (r.width().max(400.0), r.height().max(300.0));
                    let x = o.x.clamp(main.left(), (main.right() - w.min(main.width())).max(main.left()));
                    let y = o.y.clamp(main.top(), (main.bottom() - h.min(main.height())).max(main.top()));
                    self.detached.push(Detached::new(tab, [x, y, w, h]));
                    self.gather_windows.push(tab);
                }
            }
        }
        // windows to gather: placed back over Gear Comp, visible, in front
        let gather = std::mem::take(&mut self.gather_windows);
        let mut k = 0;
        for d in self.detached.iter_mut() {
            if gather.contains(&d.tab) {
                let r = if d.rect[0] >= main.left() - 1.0 && d.rect[1] >= main.top() - 1.0 && d.rect[0] < main.right() && d.rect[1] < main.bottom() {
                    d.rect
                } else {
                    over_main(k, d.rect[2], d.rect[3])
                };
                d.rect = r;
                let vid = egui::ViewportId::from_hash_of(("adam_window", d.tab));
                ctx.send_viewport_cmd_to(vid, egui::ViewportCommand::OuterPosition(egui::pos2(r[0], r[1])));
                ctx.send_viewport_cmd_to(vid, egui::ViewportCommand::Minimized(false));
                ctx.send_viewport_cmd_to(vid, egui::ViewportCommand::Visible(true));
                if !background::behind() {
                    ctx.send_viewport_cmd_to(vid, egui::ViewportCommand::Focus);
                }
                k += 1;
            }
        }
        let mut back = Vec::new();
        let mut moved = Vec::new();
        // a detached window dragged by its grip (screen point of the pointer, in pixels: each
        // window counts in the points of its own screen, 150 % here and 200 % there, so only
        // pixels compare across screens): over a panel of the main window that panel lights up;
        // released there, the window goes back into it
        let mut snap_over: Option<egui::Pos2> = None;
        let mut snap_drop: Option<(Tab, egui::Pos2)> = None;
        // keys and clicks from detached windows: the main window does not see them (before,
        // Delete in a detached graph did not enter the history and Ctrl+Z was ignored there)
        let (mut acted, mut undo, mut redo) = (false, false, false);
        let mut forward = Vec::new();
        // the assistant's guide step: shown in the detached window that holds its element
        let gstep = self.engine.guide.as_ref().and_then(|g| g.current().map(|s| (s.ui.clone(), s.text.clone(), g.rev)));
        // leaves of the detached windows (key, window's inner rect on screen in its points, its
        // pixels per point, leaves in its points): a window dragged over one of them docks there
        type WinLeaves = Vec<(Tab, egui::Rect, f32, Vec<(egui_dock::NodePath, egui::Rect)>)>;
        let mut win_leaves: WinLeaves = Vec::new();
        // tabs dragged out of a detached window's group: windows of their own
        let mut spawned: Vec<(Tab, [f32; 4])> = Vec::new();
        let hint = self.snap_hint.take();
        for d in self.detached.clone() {
            let id = egui::ViewportId::from_hash_of(("adam_window", d.tab));
            let builder = egui::ViewportBuilder::default()
                .with_title(d.title())
                .with_position([d.rect[0], d.rect[1]])
                .with_inner_size([d.rect[2], d.rect[3]])
                .with_icon(window_icon());
            let (builder, made) = background::extra(ctx, id, builder);
            ctx.show_viewport_immediate(id, builder, |ui, _class| {
                background::frame(ui.ctx());
                // F11 in a detached window: that window in full screen (not remembered)
                if ui.ctx().input(|i| keys::pressed(i, Act::FullScreen)) {
                    let on = !ui.ctx().input(|i| i.viewport().fullscreen.unwrap_or(false));
                    ui.ctx().send_viewport_cmd(egui::ViewportCommand::Fullscreen(on));
                }
                if frozen {
                    ui.disable();
                }
                // its header, as a card's in the main window: the grip (drag it onto a panel of
                // the main window to put it back there), its name, back into the main window
                let pal = crate::gear_theme::look().pal;
                egui::Panel::top(egui::Id::new(("adam_window_head", d.tab))).exact_size(34.0).show_separator_line(false).frame(egui::Frame::new().fill(pal.surface).inner_margin(egui::Margin::symmetric(10, 0))).show(ui, |ui| {
                    ui.horizontal_centered(|ui| {
                        // the whole bar left of the button is the grip (its dots, then the name)
                        let bar_w = (ui.available_width() - 30.0).max(40.0);
                        let (bar, grip) = ui.allocate_exact_size(egui::vec2(bar_w, 24.0), egui::Sense::click_and_drag());
                        let ink = if grip.hovered() || grip.dragged() { pal.ink } else { pal.ink_muted };
                        let gr = egui::Rect::from_min_size(bar.min, egui::vec2(18.0, 24.0));
                        crate::icons::paint(ui.painter(), egui::Rect::from_center_size(gr.center(), egui::vec2(10.0, 14.0)), "grip", ink, ink);
                        let names = d.tabs().iter().map(|t| t.label().to_string()).collect::<Vec<_>>().join(", ");
                        ui.painter().text(egui::pos2(gr.right() + 8.0, bar.center().y), egui::Align2::LEFT_CENTER, names, egui::TextStyle::Body.resolve(ui.style()), pal.ink);
                        let grip = grip.on_hover_text(t("Drag onto a panel, of the main window or of another window: over its middle the window joins it as a tab, over one of its sides it takes that side. Double-click: back into the main window.")).on_hover_cursor(egui::CursorIcon::Grab);
                        if grip.double_clicked() {
                            back.push(d.tab);
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if crate::icons::button(ui, "rattacher", 14.0, t("Back into the main window")).clicked() {
                                back.push(d.tab);
                            }
                        });
                        let (inner, outer) = ui.ctx().input(|i| (i.viewport().inner_rect, i.viewport().outer_rect));
                        // the pointer on screen: the system's (the window's own position lags a frame
                        // behind while it moves, and following it would make the window run away)
                        let at = grip.interact_pointer_pos().and_then(|p| os_cursor_screen(ui.ctx()).or_else(|| inner.map(|r| r.min + p.to_vec2())));
                        if grip.drag_started() {
                            if let (Some(g), Some(o)) = (at, outer) {
                                self.snap_grab = Some((d.tab, g - o.min));
                            }
                        }
                        if let (Some(g), Some((tab, off))) = (at, self.snap_grab) {
                            if tab == d.tab && (grip.dragged() || grip.drag_stopped()) {
                                // the window follows the pointer
                                ui.ctx().send_viewport_cmd(egui::ViewportCommand::OuterPosition(g - off));
                                let ppp = ui.ctx().pixels_per_point();
                                snap_over = Some(g * ppp);
                                if grip.drag_stopped() {
                                    snap_drop = Some((tab, g * ppp));
                                    self.snap_grab = None;
                                }
                            }
                        }
                    });
                });
                // its panels, as in the main window: tabs, + to add one, side by side
                let mut dk = d.dock.clone().unwrap_or_else(|| egui_dock::DockState::new(vec![d.tab]));
                egui::CentralPanel::default().frame(egui::Frame::NONE.fill(crate::gear_theme::look().pal.ground)).show(ui, |ui| {
                    let mut style = crate::theme::dock_style(ui.style());
                    style.buttons.add_tab_align = egui_dock::TabAddAlign::Left;
                    egui_dock::DockArea::new(&mut dk)
                        .id(egui::Id::new(("adam_window_dock", d.tab)))
                        .style(style)
                        .show_leaf_collapse_buttons(false)
                        .show_leaf_close_all_buttons(false)
                        .show_close_buttons(false)
                        .show_add_buttons(true)
                        .show_add_popup(true)
                        .show_inside(ui, &mut Tabs { app: self, in_window: Some(d.tab) });
                });
                let inner_now = ui.ctx().input(|i| i.viewport().inner_rect);
                // a tab dragged out of the group and released: a window of its own, where it is
                if !ui.ctx().input(|i| i.pointer.any_down()) {
                    let floating: Vec<(egui_dock::SurfaceIndex, egui::Rect, Vec<Tab>)> = dk
                        .iter_surfaces_indexed()
                        .filter_map(|(si, s)| match s {
                            egui_dock::Surface::Window(tree, ws) => Some((si, ws.rect(), tree.tabs().copied().collect())),
                            _ => None,
                        })
                        .collect();
                    for (si, r, tabs) in floating {
                        dk.remove_surface(si);
                        let o = inner_now.map_or(egui::Pos2::ZERO, |w| w.min) + r.min.to_vec2();
                        for (k, t) in tabs.into_iter().enumerate() {
                            spawned.push((t, [o.x + 30.0 * k as f32, o.y + 30.0 * k as f32, r.width().max(400.0), r.height().max(300.0)]));
                        }
                    }
                }
                if let Some(inr) = inner_now {
                    let leaves = dk.iter_leaves().filter(|(p, l)| p.surface == egui_dock::SurfaceIndex::main() && l.rect.is_positive()).map(|(p, l)| (p, l.rect)).collect();
                    win_leaves.push((d.tab, inr, ui.ctx().pixels_per_point(), leaves));
                }
                // where a dragged window will go in this one, lit
                if let Some((k, zone)) = hint {
                    if k == d.tab {
                        let accent = crate::gear_theme::look().pal.accent;
                        ui.ctx().layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("adam_snap_hint"))).rect(zone.shrink(5.0), 10.0, accent.gamma_multiply(0.22), egui::Stroke::new(2.0, accent), egui::StrokeKind::Inside);
                    }
                }
                if let Some(w) = self.detached.iter_mut().find(|w| w.tab == d.tab) {
                    w.dock = Some(dk);
                }
                if let Some((u, text, rev)) = &gstep {
                    guide_ui::detached_overlay(ui.ctx(), u, text, *rev);
                }
                guide_ui::paint_flash(ui.ctx());
                let (close, outer, inner) = ui.ctx().input(|i| (i.viewport().close_requested(), i.viewport().outer_rect, i.viewport().inner_rect));
                // its place (the frame's corner, as the window is placed) and the size of its
                // inside (as it is made): the frame's size reopened it larger each time
                if let (Some(o), Some(i)) = (outer, inner) {
                    moved.push((d.tab, [o.min.x, o.min.y, i.width(), i.height()]));
                }
                // moved by the system title bar: the button held, the pointer above the window's
                // content, the window elsewhere than last frame but the same size (resized from its
                // top edge or a top corner it moves too, and must not dock); it docks like the grip
                // on release
                if self.snap_grab.is_none() {
                    if let (Some(o), Some(inr), Some(c)) = (outer, inner, os_cursor_screen(ui.ctx())) {
                        let last = self.title_last.iter().find(|(t, _)| *t == d.tab).map(|(_, r)| *r);
                        let held = os_left_down();
                        let px = c * ui.ctx().pixels_per_point();
                        if self.title_drag == Some(d.tab) {
                            if held {
                                snap_over = Some(px);
                            } else {
                                snap_drop = Some((d.tab, px));
                                self.title_drag = None;
                            }
                            ui.ctx().request_repaint();
                        } else if held && last.is_some_and(|r| r.min != o.min && (r.size() - o.size()).abs().max_elem() < 1.0) && c.y < inr.top() && o.contains(c) {
                            self.title_drag = Some(d.tab);
                            snap_over = Some(px);
                            ui.ctx().request_repaint();
                        }
                        self.title_last.retain(|(t, _)| *t != d.tab);
                        self.title_last.push((d.tab, o));
                    }
                }
                if frozen {
                    if close {
                        ui.ctx().send_viewport_cmd(egui::ViewportCommand::CancelClose);
                    }
                    return;
                }
                if close {
                    back.push(d.tab);
                }
                let typing = graph_ui::text_field_focused(ui.ctx());
                let km = keys::keymap();
                ui.ctx().input(|i| {
                    acted |= i.pointer.any_released() || i.events.iter().any(|e| matches!(e, egui::Event::Key { pressed: true, .. }));
                    if !typing && history_keys_allowed(i) {
                        let r = keys::pressed(i, Act::Redo);
                        redo |= r;
                        undo |= !r && keys::pressed(i, Act::Undo);
                    }
                    // main window shortcuts (menus, proxy): replayed there
                    if !typing {
                        for e in &i.events {
                            if let egui::Event::Key { key, pressed: true, repeat: false, modifiers, .. } = e {
                                use egui::Key as K;
                                let cmd = modifiers.command && (matches!(key, K::N | K::O | K::S | K::I | K::Comma | K::Q | K::P | K::U | K::B) || (modifiers.shift && *key == K::A));
                                // Alt+A (team tree), Alt+L (Light Mixer), Alt+T, Alt+X…: the main window's;
                                // Alt+Y, Alt+H, Alt+D, Alt+digit (zoom), Alt+Up / Down (file versions) and Alt+E (expression
                                // arrows) belong to the graph, Alt+Z to the viewer, handled in their own window
                                let digit = matches!(key, K::Num0 | K::Num1 | K::Num2 | K::Num3 | K::Num4 | K::Num5 | K::Num6 | K::Num7 | K::Num8 | K::Num9);
                                let alt = modifiers.alt && !modifiers.command && !matches!(key, K::Y | K::H | K::D | K::Z | K::ArrowUp | K::ArrowDown | K::E) && !digit;
                                // F7 alone renders; Ctrl / Shift + F7 are the graph's locations
                                let f7 = *key == K::F7 && !modifiers.command && !modifiers.shift && !modifiers.alt;
                                // and the key the user gave an action read everywhere (undo, redo and
                                // full screen are this window's own)
                                let combo = keys::Combo { ctrl: modifiers.command, shift: modifiers.shift, alt: modifiers.alt, key: *key, pad: false };
                                let global = keys::ACTIONS.iter().any(|d| {
                                    d.ctx == [keys::Context::Global] && km.is_set(d.act) && !matches!(d.act, Act::Undo | Act::Redo | Act::FullScreen) && km.fires(d.act, &combo)
                                });
                                if cmd || alt || global || f7 || *key == K::F1 {
                                    forward.push((*key, *modifiers));
                                }
                            }
                        }
                    }
                });
            });
            if made {
                background::show(ctx, id);
            }
        }
        if undo {
            self.undo_step();
        } else if redo {
            self.redo_step();
        }
        if acted {
            self.graph_ui.acted = true;
        }
        if !forward.is_empty() {
            self.forward_keys.extend(forward);
            ctx.request_repaint_of(egui::ViewportId::ROOT);
        }
        // the pointer's screen pixels in the main window's points (its screen's scale)
        let main_ppp = ctx.pixels_per_point();
        let in_main = |px: egui::Pos2| px / main_ppp;
        // the panel of the main window under a dragged window's pointer (screen pixels): lit up,
        // and where it goes back when released
        let leaf_at = |dock: &egui_dock::DockState<Tab>, px: egui::Pos2| -> Option<(egui_dock::NodePath, egui::Rect)> {
            let g = in_main(px);
            let p = g - main.min.to_vec2();
            if !main.contains(g) {
                return None;
            }
            dock.iter_leaves().filter(|(path, l)| path.surface == egui_dock::SurfaceIndex::main() && !l.tab_bar_hidden && l.rect.contains(p)).map(|(path, l)| (path, l.rect)).next()
        };
        // the window being dragged, and a detached window's panel under the pointer (not its own)
        let dragged = self.snap_grab.map(|(t, _)| t).or(self.title_drag).or(snap_drop.map(|(t, _)| t));
        // (screen pixels in, the point in that window's own points out)
        let over_window = |px: egui::Pos2| -> Option<(Tab, egui_dock::NodePath, egui::Rect, egui::Pos2)> {
            win_leaves.iter().filter(|(k, inr, ppp, _)| Some(*k) != dragged && inr.contains(px / *ppp)).find_map(|(k, inr, ppp, leaves)| {
                let p = px / *ppp - inr.min.to_vec2();
                leaves.iter().find(|(_, r)| r.contains(p)).map(|(path, r)| (*k, *path, *r, p))
            })
        };
        if let Some(g) = snap_over {
            if let Some((k, _, r, p)) = over_window(g) {
                self.snap_hint = Some((k, dock_zone(r, p).1));
                ctx.request_repaint();
            }
        }
        if let Some(g) = snap_over.filter(|g| over_window(*g).is_none()) {
            if let Some((_, r)) = leaf_at(&self.dock, g) {
                let accent = crate::gear_theme::look().pal.accent;
                let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("adam_snap_target")));
                // the panel, faint; the place the window will take, lit
                painter.rect_stroke(r.shrink(3.0), 12.0, egui::Stroke::new(1.0, accent.gamma_multiply(0.5)), egui::StrokeKind::Inside);
                let (_, zone) = dock_zone(r, in_main(g) - main.min.to_vec2());
                painter.rect(zone.shrink(5.0), 10.0, accent.gamma_multiply(0.22), egui::Stroke::new(2.0, accent), egui::StrokeKind::Inside);
            }
            ctx.request_repaint();
        }
        // dropped on a detached window: all its panels join that window's group
        if let Some((tab, g)) = snap_drop {
            if let Some((k, path, r, p)) = over_window(g) {
                let tabs = self.detached.iter().find(|d| d.tab == tab).map(|d| d.tabs()).unwrap_or_default();
                self.detached.retain(|d| d.tab != tab);
                if let Some(w) = self.detached.iter_mut().find(|w| w.tab == k) {
                    let dk = w.dock_mut();
                    match dock_zone(r, p).0 {
                        Some(split) if !tabs.is_empty() => {
                            dk.split(path, split, 0.5, egui_dock::Node::leaf_with(tabs));
                        }
                        _ => {
                            dk.set_focused_node_and_surface(path);
                            for t in tabs {
                                dk.push_to_focused_leaf(t);
                            }
                        }
                    }
                }
                moved.retain(|(t, _)| *t != tab);
                snap_drop = None;
            }
        }
        if let Some((tab, g)) = snap_drop {
            if let Some((path, r)) = leaf_at(&self.dock, g) {
                let (side, _) = dock_zone(r, in_main(g) - main.min.to_vec2());
                let tabs = self.detached.iter().find(|d| d.tab == tab).map(|d| d.tabs()).unwrap_or_else(|| vec![tab]);
                self.detached.retain(|d| d.tab != tab);
                // over a maximised panel the dock is a temporary one: the layout comes back first,
                // with the window beside the maximised panel, or it would be lost on un-maximising
                if let Some(before) = self.max_restore.take() {
                    self.dock = before;
                } else {
                    self.dock.set_focused_node_and_surface(path);
                }
                match side {
                    // a side: the panel is split, the window takes half of it on that side
                    Some(split) if self.dock.iter_leaves().any(|(p, _)| p == path) => {
                        self.dock.split(path, split, 0.5, egui_dock::Node::leaf_with(tabs));
                    }
                    _ => {
                        for t in tabs {
                            self.dock.push_to_focused_leaf(t);
                        }
                    }
                }
                moved.retain(|(t, _)| *t != tab);
            }
        }
        // each detached window owned by the main window (Windows): above it, never lost behind
        // other programs when Gear Comp is clicked, minimised with it
        self.owned.retain(|(t, _)| self.detached.iter().any(|d| d.tab == *t));
        for d in &self.detached {
            if let Some(h) = own_window(self.main_hwnd, &d.title()) {
                if !self.owned.iter().any(|(t, o)| *t == d.tab && *o == h) {
                    self.owned.retain(|(t, _)| *t != d.tab);
                    self.owned.push((d.tab, h));
                }
            }
        }
        // remembered position and size (for workspaces), without sending a command to the window
        self.detached_rects = moved;
        for tab in back {
            let tabs = self.detached.iter().find(|d| d.tab == tab).map(|d| d.tabs()).unwrap_or_else(|| vec![tab]);
            self.detached.retain(|d| d.tab != tab);
            if let Some(before) = self.max_restore.take() {
                self.dock = before;
            }
            for t in tabs {
                self.dock.push_to_focused_leaf(t);
            }
        }
        // a panel chosen with + (or the tab's menu) in a detached window: into that window's group
        if let (Some(key), Some((path, tab))) = (self.dock_add_in, self.dock_add) {
            self.dock_add_in = None;
            self.dock_add = None;
            let only = self.detached.iter().find(|w| w.tab == key).is_some_and(|w| w.tabs() == vec![tab]);
            if !only && self.detached.iter().any(|w| w.tab == key) {
                if let Some(tp) = self.dock.find_tab(&tab) {
                    self.dock.remove_tab(tp);
                }
                for w in self.detached.iter_mut() {
                    let dk = w.dock_mut();
                    if let Some(tp) = dk.find_tab(&tab) {
                        dk.remove_tab(tp);
                    }
                }
                if let Some(w) = self.detached.iter_mut().find(|w| w.tab == key) {
                    let dk = w.dock_mut();
                    if dk.iter_leaves().any(|(p, _)| p == path) {
                        dk.set_focused_node_and_surface(path);
                        dk.push_to_focused_leaf(tab);
                    } else {
                        dk.push_to_first_leaf(tab);
                    }
                }
            }
        }
        for (t, rect) in spawned {
            if !self.detached.iter().any(|d| d.has(t)) && self.dock.find_tab(&t).is_none() {
                self.detached.push(Detached::new(t, rect));
            }
        }
        self.tidy_detached();
    }

    /// Takes `tab` out of the detached window holding it.
    fn undetach(&mut self, tab: Tab) {
        for w in self.detached.iter_mut() {
            if w.dock.is_none() {
                continue;
            }
            let dk = w.dock_mut();
            if let Some(tp) = dk.find_tab(&tab) {
                dk.remove_tab(tp);
            }
        }
        self.detached.retain(|w| w.dock.is_some() || w.tab != tab);
        self.tidy_detached();
    }

    /// Empty detached windows go; a window whose key panel left is keyed by its first one.
    fn tidy_detached(&mut self) {
        self.detached.retain(|w| !w.tabs().is_empty());
        for w in self.detached.iter_mut() {
            let tabs = w.tabs();
            if !tabs.contains(&w.tab) {
                w.tab = tabs[0];
            }
        }
    }

    /// Current workspace (layout + detached windows and their position).
    fn current_workspace(&self, name: &str) -> Workspace {
        let detached = self
            .detached
            .iter()
            .map(|d| Detached { tab: d.tab, rect: self.detached_rects.iter().find(|(t, _)| *t == d.tab).map(|(_, r)| *r).unwrap_or(d.rect), dock: d.dock.clone() })
            .collect();
        Workspace { name: name.to_string(), dock: self.max_restore.clone().unwrap_or_else(|| self.dock.clone()), detached }
    }

    /// The main window in full screen or back (F11, View menu); remembered in the preferences.
    fn toggle_fullscreen(&mut self, ctx: &egui::Context) {
        let on = !ctx.input(|i| i.viewport().fullscreen.unwrap_or(false));
        ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(on));
        if background::keeps_layout() {
            self.prefs.fullscreen = on;
            self.prefs.save();
        }
    }

    /// Switches to a workspace (preset or saved).
    pub fn apply_workspace(&mut self, name: &str) {
        // the Assistant workspace: its panel open
        if name == "Assistant" {
            self.set_assistant_open(true);
        }
        let ws = self.user_workspaces.iter().find(|w| w.name == name).cloned().or_else(|| builtin_workspace(name));
        if let Some(ws) = ws {
            self.max_restore = None;
            self.column_fit = builtin_workspace(name).is_some() && !self.user_workspaces.iter().any(|w| w.name == name);
            self.timeline_hidden = None;
            self.dock = ws.dock;
            self.detached = ws.detached;
            self.workspace = ws.name;
        }
    }

    /// Saves the current layout under a name (replaces a workspace with the same name).
    pub fn save_workspace(&mut self, name: &str) {
        let name = name.trim();
        if name.is_empty() {
            return;
        }
        let ws = self.current_workspace(name);
        self.user_workspaces.retain(|w| w.name != name);
        self.user_workspaces.push(ws);
        self.workspace = name.to_string();
        save_user_workspaces(&self.user_workspaces);
    }

    pub fn delete_workspace(&mut self, name: &str) {
        self.user_workspaces.retain(|w| w.name != name);
        save_user_workspaces(&self.user_workspaces);
    }

    /// Workspace choice: presets, then the user's ones; save, delete.
    pub fn workspace_menu(&mut self, ui: &mut egui::Ui) {
        for name in BUILTIN_WORKSPACES {
            let r = crate::theme::radio(ui, self.workspace == name, t(name));
            crate::guide_ui::mark_response(ui, t(name), &r);
            if r.clicked() {
                self.ws_actions.push(WsAction::Apply(name.to_string()));
                ui.close();
            }
        }
        if !self.user_workspaces.is_empty() {
            ui.separator();
            for name in self.user_workspaces.iter().map(|w| w.name.clone()).collect::<Vec<_>>() {
                let r = crate::theme::radio(ui, self.workspace == name, &name);
                crate::guide_ui::mark_response(ui, &name, &r);
                if r.clicked() {
                    self.ws_actions.push(WsAction::Apply(name.clone()));
                    ui.close();
                }
            }
        }
        ui.separator();
        if crate::guide_ui::button(ui, "Save workspace as…").clicked() {
            self.ws_dialog = Some(if BUILTIN_WORKSPACES.contains(&self.workspace.as_str()) { String::new() } else { self.workspace.clone() });
            ui.close();
        }
        let user = self.user_workspaces.iter().any(|w| w.name == self.workspace);
        if user && ui.button(fill(t("Update “{}”"), &[&self.workspace])).clicked() {
            self.ws_actions.push(WsAction::Save(self.workspace.clone()));
            ui.close();
        }
        if user && ui.button(fill(t("Delete “{}”"), &[&self.workspace])).clicked() {
            self.ws_actions.push(WsAction::Delete(self.workspace.clone()));
            ui.close();
        }
        ui.separator();
        // panels of their own
        let open = self.dock.find_tab(&Tab::LightMixer).is_some() || self.detached.iter().any(|d| d.has(Tab::LightMixer));
        let r = ui.button(format!("{} {}", if open { "✔" } else { "  " }, t("Light Mixer")));
        crate::guide_ui::mark_response(ui, "Light Mixer", &r);
        if r.clicked() {
            self.show_tab(Tab::LightMixer);
            ui.close();
        }
        if crate::guide_ui::button(ui, "Reset the workspace").on_hover_text(t("Puts the panels of this workspace back where they start")).clicked() {
            let n = if BUILTIN_WORKSPACES.contains(&self.workspace.as_str()) { self.workspace.clone() } else { BUILTIN_WORKSPACES[0].to_string() };
            self.ws_actions.push(WsAction::Apply(n));
            ui.close();
        }
    }

    /// Small "Save workspace as…" window.
    fn workspace_dialog(&mut self, ctx: &egui::Context) {
        let Some(mut name) = self.ws_dialog.take() else { return };
        let mut keep = true;
        let mut save = false;
        egui::Window::new(t("Save workspace as…")).collapsible(false).resizable(false).anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0]).show(ctx, |ui| {
                crate::guide_ui::mark(ui.ctx(), ui.layer_id(), t("Save workspace as…"), ui.max_rect());
            let r = ui.add(egui::TextEdit::singleline(&mut name).hint_text(t("workspace name")));
            r.request_focus();
            let named = !name.trim().is_empty();
            ui.horizontal(|ui| {
                if crate::guide_ui::button_enabled(ui, named, "Save").clicked() || (named && ui.input(|i| i.key_pressed(egui::Key::Enter))) {
                    save = true;
                }
                if crate::guide_ui::button(ui, "Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    keep = false;
                }
            });
        });
        if save {
            self.ws_actions.push(WsAction::Save(name));
        } else if keep {
            self.ws_dialog = Some(name);
        }
    }

    /// View > Clear memory cache: RAM and graphics card
    /// emptied, read-ahead started again from the current frame.
    pub fn clear_memory(&mut self) -> u64 {
        let freed = self.engine.clear_memory();
        self.prefetch_at = None;
        self.message = fill(t("Memory cache cleared: {} GB let go; frames are read again from the files"), &[&format!("{:.1}", freed as f64 / (1u64 << 30) as f64)]);
        freed
    }

    /// Opens or closes the Assistant's panel (remembered for the next sessions).
    pub fn set_assistant_open(&mut self, open: bool) {
        if self.assistant.prefs.panel_open != open {
            self.assistant.prefs.panel_open = open;
            self.assistant.prefs.save();
        }
    }

    /// Reopens a closed window (or shows it if it is already there).
    pub fn show_tab(&mut self, tab: Tab) {
        if tab == Tab::Assistant {
            self.set_assistant_open(true);
            return;
        }
        if self.detached.iter().any(|d| d.has(tab)) {
            return;
        }
        if let Some(path) = self.dock.find_tab(&tab) {
            let _ = self.dock.set_active_tab(path);
        } else if let (Tab::Addon(_), Some((node, _))) = (tab, self.dock.find_main_surface_tab(&Tab::Properties)) {
            // an add-on's panel needs height: under the Properties of the node it is about
            self.dock.main_surface_mut().split_below(node, 0.35, vec![tab]);
        } else {
            self.dock.push_to_focused_leaf(tab);
        }
    }

    /// Whether a panel is in the window or in one of its separate windows, behind another tab or not.
    pub fn has_tab(&self, tab: Tab) -> bool {
        self.dock.find_tab(&tab).is_some() || self.detached.iter().any(|d| d.has(tab))
    }

    /// Closes a panel, wherever it is.
    pub fn hide_tab(&mut self, tab: Tab) {
        if let Some(path) = self.dock.find_tab(&tab) {
            self.dock.remove_tab(path);
        }
        if self.detached.iter().any(|d| d.has(tab)) {
            self.undetach(tab);
        }
    }
}

/// A group of the viewer bar (inside a wrapped row): goes to the next line before it is drawn
/// when it no longer fits, from its width at the previous frame (a group only knows its size
/// once drawn, so the wrapped row could not move it and it ran under the next panel).
/// An image of the viewer, tile by tile: kept around the render region while it is on.
struct RegionImage {
    node: Option<usize>,
    level: u32,
    tiles: Vec<adam_core::TileCoord>,
    slots: Vec<adam_engine::TileRef>,
}

/// Height of a group of the viewer bar: controls of 24 px, 2 px around them, the 1 px thread.
const BAR_GROUP_H: f32 = 30.0;

/// A group of the viewer bar: the tools that work together on a discreet band of grey, lighter
/// and darker in turn, wrapped to the next line as a whole. A small arrow at its left folds it to
/// `summary` (where it stands), remembered across sessions.
fn bar_group(ui: &mut egui::Ui, key: &str, name: &str, add: impl FnOnce(&mut egui::Ui)) {
    let id = ui.id().with(("bar_group", key));
    let w: f32 = ui.ctx().data(|d| d.get_temp(id)).unwrap_or(0.0);
    let row_start = ui.cursor().left() <= ui.max_rect().left() + 1.0;
    if !row_start && ui.cursor().left() + w > ui.max_rect().right() {
        ui.end_row();
    }
    // the row as tall as a group before the group is laid in it. A wrapped row starts with no
    // height and centres each thing in what the things before it gave it: the groups, all 30 px,
    // stood a little lower one after the other (6 px from the first to the last of a row)
    ui.set_row_height(BAR_GROUP_H);
    // Gear: a pill outlined with a `line` thread, a chevron on its left to fold it; folded, only
    // its name in a `sunken` pill (a click unfolds it)
    let pal = crate::gear_theme::look().pal;
    let fold_id = egui::Id::new(("bar_fold", key));
    let mut folded = ui.ctx().data_mut(|d| *d.get_persisted_mut_or(fold_id, false));
    let r = if folded {
        let r = egui::Frame::new()
            .fill(pal.sunken)
            .corner_radius(255)
            .inner_margin(egui::Margin::symmetric(12, 6))
            .show(ui, |ui| ui.label(egui::RichText::new(name).color(pal.ink_muted)))
            .response
            .interact(egui::Sense::click())
            .on_hover_text(t("Show these tools"))
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        if r.clicked() {
            folded = false;
        }
        r
    } else {
        egui::Frame::new()
            .stroke(egui::Stroke::new(1.0, pal.line))
            .corner_radius(255)
            .inner_margin(egui::Margin { left: 4, right: 5, top: 2, bottom: 2 })
            .show(ui, |ui| {
                // Gear: rows of 30 px (controls of 24 inside a 2 px margin and the thread). The
                // controls' height is set before the row is made, so the row starts at it: set
                // inside, the row started at the usual 18 px, centred in the 24 the group offers,
                // and grew downwards from there, the group 3 px lower than its place
                ui.spacing_mut().interact_size.y = 24.0;
                ui.spacing_mut().button_padding.y = 2.0;
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if crate::icons::button(ui, "chevron-gauche", 10.0, t("Fold these tools")).clicked() {
                        folded = true;
                    }
                    ui.spacing_mut().item_spacing.x = 6.0;
                    add(ui);
                })
            })
            .response
    };
    ui.ctx().data_mut(|d| d.insert_persisted(fold_id, folded));
    let w2 = r.rect.width();
    if (w2 - w).abs() > 0.5 {
        ui.ctx().data_mut(|d| d.insert_temp(id, w2));
        ui.ctx().request_repaint();
    }
}

/// A labelled value in a pill (Gear: "Expo  0.0"): the value in mono on a `raised` pill, to
/// drag or type; double-click: back to `default`.
fn value_pill(ui: &mut egui::Ui, label: &str, v: &mut f32, range: std::ops::RangeInclusive<f32>, default: f32, speed: f64, decimals: usize) -> egui::Response {
    let pal = crate::gear_theme::look().pal;
    egui::Frame::new()
        .fill(pal.sunken)
        .corner_radius(255)
        .inner_margin(egui::Margin { left: 10, right: 2, top: 0, bottom: 0 })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().interact_size.y = 20.0;
                ui.spacing_mut().button_padding.y = 1.0;
                ui.label(egui::RichText::new(label).color(pal.ink));
                let r = ui
                    .scope(|ui| {
                        let w = &mut ui.visuals_mut().widgets;
                        for s in [&mut w.inactive, &mut w.hovered, &mut w.active] {
                            s.bg_fill = pal.raised;
                            s.weak_bg_fill = pal.raised;
                            s.corner_radius = egui::CornerRadius::same(255);
                        }
                        ui.style_mut().override_text_style = Some(egui::TextStyle::Monospace);
                        crate::numfield::add(ui, egui::DragValue::new(v).range(range).speed(speed).fixed_decimals(decimals))
                    })
                    .inner;
                if r.double_clicked() {
                    *v = default;
                }
                r
            })
            .inner
        })
        .inner
}

/// Gear Comp windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Tab {
    Viewer,
    Graph,
    Properties,
    Histogram,
    /// Curve editor.
    Curves,
    /// Keys of every animated node over a frame ruler, Read nodes as bars (dopesheet.rs).
    DopeSheet,
    /// The Light Mix node's lights.
    LightMixer,
    /// Conversation with the language model.
    Assistant,
    /// Waveform, RGB parade and vectorscope.
    Scopes,
    /// Python: code, Run, output (script_host.rs).
    ScriptEditor,
    /// The background renders (render_queue.rs).
    Renders,
    /// The timeline on one line: ruler, in / out, cache, keys (its own card; playback is in the
    /// viewer's info bar).
    Timeline,
    /// A panel registered by a Python script, by the hash of its id (script_host::panel_key).
    Script(u64),
    /// Another viewer than the first one (New Viewer), by its number in the scene (viewers.rs).
    ExtraViewer(u8),
    /// A panel of an add-on, by the hash of its id (addon_panels.rs).
    Addon(u64),
}

impl Tab {
    /// The dockable windows (the Assistant is a panel of its own at the right edge: its variant
    /// stays for the layouts saved before, which give it up on loading).
    pub const ALL: [Tab; 11] = [Tab::Viewer, Tab::Timeline, Tab::Graph, Tab::Properties, Tab::Histogram, Tab::Scopes, Tab::Curves, Tab::DopeSheet, Tab::LightMixer, Tab::ScriptEditor, Tab::Renders];

    pub fn label(self) -> &'static str {
        match self {
            Tab::Viewer => t("Viewer"),
            Tab::Timeline => t("Timeline"),
            Tab::Graph => t("Node Graph"),
            Tab::Properties => t("Properties"),
            Tab::Histogram => t("Histogram"),
            Tab::Scopes => t("Scopes"),
            Tab::Curves => t("Animation"),
            Tab::DopeSheet => t("Dope Sheet"),
            Tab::LightMixer => t("Light Mixer"),
            Tab::Assistant => t("Assistant"),
            Tab::ScriptEditor => t("Script Editor"),
            Tab::Renders => t("Renders"),
            Tab::Script(k) => script_host::panel_title(k),
            Tab::ExtraViewer(k) => viewers::extra_label(k),
            Tab::Addon(_) => addon_panels::title(self),
        }
    }
}

/// Height of a window holding the histogram alone: its card (145, Gear mock-ups) and half a gap.
const HIST_WINDOW_H: f32 = 153.0;

/// A window holding only the histogram, above or below another one: as tall as the histogram,
/// the other one takes the rest (it was half empty).
/// The right column of the default layouts (Properties, Histogram) at `w` points, the Gear
/// mock-ups' width, once the dock knows its size (true when done). Resizable afterwards.
/// The info bar's zoom: the percentage the image is shown at, or a dash while the viewer has no image (the fit
/// of nothing gave "58252 %": the empty viewer counts as one pixel, stretched over the whole view).
fn zoom_label(scale: f32, has_image: bool) -> String {
    if has_image { format!("{:.0} %", 100.0 / scale) } else { "–".to_string() }
}

fn fit_column(dock: &mut egui_dock::DockState<Tab>, w: f32) -> bool {
    use egui_dock::{Node, NodeIndex};
    let tree = dock.main_surface_mut();
    if tree.is_empty() {
        return true;
    }
    let right_has_props = {
        let r = NodeIndex::root().right();
        let mut stack = vec![r];
        let mut found = false;
        while let Some(n) = stack.pop() {
            if n.0 >= tree.len() {
                continue;
            }
            if tree[n].tabs().is_some_and(|t| t.contains(&Tab::Properties)) {
                found = true;
            }
            stack.extend([n.left(), n.right()]);
        }
        found
    };
    let gap = crate::gear_theme::look().gap;
    // the graph under the viewer and the timeline: 270 px high (Gear mock-ups)
    for i in 0..tree.len() {
        let (top, bottom) = (NodeIndex(i).left(), NodeIndex(i).right());
        if bottom.0 >= tree.len() || !tree[bottom].tabs().is_some_and(|t| t.first() == Some(&Tab::Graph)) {
            continue;
        }
        let _ = top;
        if let Node::Vertical(split) = &mut tree[NodeIndex(i)] {
            let h = split.rect.height();
            if h > 2.0 * 270.0 {
                split.fraction = 1.0 - (270.0 + gap * 0.5) / h;
            }
        }
    }
    match &mut tree[NodeIndex::root()] {
        Node::Horizontal(split) if right_has_props => {
            let total = split.rect.width();
            if total < 2.0 * w {
                return total > 0.0;
            }
            // the separator takes half a gap on each side, less the 2 px egui_dock keeps for itself (measured)
            split.fraction = 1.0 - (w + gap * 0.5 - 2.0) / total;
            true
        }
        _ => true,
    }
}

fn fit_histogram(dock: &mut egui_dock::DockState<Tab>) {
    use egui_dock::{Node, NodeIndex};
    let tree = dock.main_surface_mut();
    let only_hist = |n: &Node<Tab>| n.tabs().is_some_and(|t| t == [Tab::Histogram]);
    for i in 0..tree.len() {
        let (top, bottom) = (NodeIndex(i).left(), NodeIndex(i).right());
        if bottom.0 >= tree.len() {
            continue;
        }
        let (top_h, bottom_h) = (only_hist(&tree[top]), only_hist(&tree[bottom]));
        if let Node::Vertical(split) = &mut tree[NodeIndex(i)] {
            let h = split.rect.height();
            if h > 2.0 * HIST_WINDOW_H {
                if top_h && !bottom_h {
                    split.fraction = HIST_WINDOW_H / h;
                } else if bottom_h && !top_h {
                    split.fraction = 1.0 - HIST_WINDOW_H / h;
                }
            }
        }
    }
}

/// Default layout: viewer top left, graph below, histogram and properties
/// on the right.
pub fn default_layout() -> egui_dock::DockState<Tab> {
    let mut d = egui_dock::DockState::new(vec![Tab::Viewer]);
    let s = d.main_surface_mut();
    let [left, right] = s.split_right(egui_dock::NodeIndex::root(), 0.76, vec![Tab::Properties]);
    s.split_above(right, 0.22, vec![Tab::Histogram]);
    s.split_below(left, 0.62, vec![Tab::Graph, Tab::Curves]);
    add_timeline(&mut d);
    d
}

/// The timeline card under the viewer, if the layout has none (once per layout: a timeline the
/// user closes stays closed).
pub fn add_timeline(dock: &mut egui_dock::DockState<Tab>) {
    if dock.find_tab(&Tab::Timeline).is_some() {
        return;
    }
    let Some(tp) = dock.find_tab(&Tab::Viewer) else { return };
    if tp.surface != egui_dock::SurfaceIndex::main() {
        return;
    }
    dock.main_surface_mut().split_below(tp.node, 0.92, vec![Tab::Timeline]);
}

/// Each split's fraction (by node index), to tell afterwards which ones a drag moved.
fn split_fractions(dock: &egui_dock::DockState<Tab>) -> Vec<(usize, f32)> {
    use egui_dock::{Node, NodeIndex};
    let tree = dock.main_surface();
    (0..tree.len())
        .filter_map(|i| match &tree[NodeIndex(i)] {
            Node::Horizontal(s) | Node::Vertical(s) => Some((i, s.fraction)),
            _ => None,
        })
        .collect()
}

/// Gear, every window stretches: each gap between two cards is a handle (egui_dock drags it).
/// Hovered, a 2 px rounded `line_control` thread along its middle; dragged, in the accent. The
/// smallest sizes: a column 280 wide, a card 60 high, the timeline 40 (and half its column at
/// most). A double-click gives the layout's size back. Returns the timeline's new height when
/// its gap was dragged or reset.
fn dock_gaps(ui: &egui::Ui, dock: &mut egui_dock::DockState<Tab>, before: &[(usize, f32)], workspace: &str, timeline_h: f32) -> Option<f32> {
    use egui_dock::{Node, NodeIndex};
    let look = crate::gear_theme::look();
    let gap = look.gap;
    let pointer = ui.input(|i| i.pointer.hover_pos());
    let (down, origin, double) = ui.input(|i| (i.pointer.primary_down(), i.pointer.press_origin(), i.pointer.button_double_clicked(egui::PointerButton::Primary)));
    let preset = builtin_workspace(workspace);
    let mut new_h = None;
    let tree = dock.main_surface_mut();
    let tree_len = tree.len();
    let only_timeline = |n: &Node<Tab>| n.tabs().is_some_and(|t| t == [Tab::Timeline]);
    // GEAR_COMP_TEST_GAP_HOVER=i: that split's gap drawn as hovered (captures)
    let test_hover: Option<usize> = std::env::var("GEAR_COMP_TEST_GAP_HOVER").ok().and_then(|v| v.trim().parse().ok());
    for i in 0..tree_len {
        let (a, b) = (NodeIndex(i).left(), NodeIndex(i).right());
        if b.0 >= tree.len() {
            continue;
        }
        let (a_tl, b_tl) = (only_timeline(&tree[a]), only_timeline(&tree[b]));
        let horizontal = matches!(tree[NodeIndex(i)], Node::Horizontal(_));
        let (Node::Horizontal(split) | Node::Vertical(split)) = &mut tree[NodeIndex(i)] else { continue };
        let rect = split.rect;
        let size = if horizontal { rect.width() } else { rect.height() };
        if size <= 0.0 {
            continue;
        }
        let mid = |f: f32| if horizontal { rect.min.x + rect.width() * f } else { rect.min.y + rect.height() * f };
        let gap_rect = |f: f32| {
            let m = mid(f);
            if horizontal {
                egui::Rect::from_min_max(egui::pos2(m - gap * 0.5, rect.min.y), egui::pos2(m + gap * 0.5, rect.max.y))
            } else {
                egui::Rect::from_min_max(egui::pos2(rect.min.x, m - gap * 0.5), egui::pos2(rect.max.x, m + gap * 0.5))
            }
        };
        // GEAR_COMP_TEST_SPLITS=i=f,…: those splits at those fractions once (captures of a drag's result)
        static SPLITS_DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if let Ok(v) = std::env::var("GEAR_COMP_TEST_SPLITS") {
            if ui.input(|inp| inp.time) > 8.0 && !SPLITS_DONE.load(std::sync::atomic::Ordering::Relaxed) {
                for kv in v.split(',') {
                    if let Some((k, f)) = kv.split_once('=').and_then(|(k, f)| Some((k.trim().parse::<usize>().ok()?, f.trim().parse::<f32>().ok()?))) {
                        if k == i {
                            split.fraction = f;
                        }
                    }
                }
                if i + 1 >= tree_len {
                    SPLITS_DONE.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        let moved = before.iter().any(|(k, f)| *k == i && (f - split.fraction).abs() > 1e-6);
        // double-click: the layout's size (the timeline: 40), else the middle
        if double && pointer.is_some_and(|p| gap_rect(split.fraction).expand(1.0).contains(p)) {
            if a_tl || b_tl {
                new_h = Some(40.0);
            } else {
                let f = preset.as_ref().and_then(|w| match w.dock.main_surface().iter().nth(i) {
                    Some(Node::Horizontal(s)) if horizontal => Some(s.fraction),
                    Some(Node::Vertical(s)) if !horizontal => Some(s.fraction),
                    _ => None,
                });
                split.fraction = f.unwrap_or(0.5);
            }
        }
        // the smallest sizes, each side
        let half = gap * 0.5;
        let min_side = |tl: bool| if horizontal { 280.0 } else if tl { 40.0 } else { 60.0 };
        let (lo, hi) = ((min_side(a_tl) + half) / size, 1.0 - (min_side(b_tl) + half) / size);
        if lo < hi {
            split.fraction = split.fraction.clamp(lo, hi);
        } else if horizontal {
            // a window too narrow for two columns of 280: 160 a side at least (a header's buttons
            // and a line of its text)
            let (lo, hi) = ((160.0 + half) / size, 1.0 - (160.0 + half) / size);
            if lo < hi {
                split.fraction = split.fraction.clamp(lo, hi);
            }
        }
        // the timeline: half its column at most; its height kept when its gap was dragged (only
        // then: a split the layout itself resized is not the user's choice)
        if !horizontal && (a_tl || b_tl) && moved && down {
            let h = if b_tl { (1.0 - split.fraction) * size - half } else { split.fraction * size - half };
            let h = h.clamp(40.0, (size * 0.5).max(40.0));
            if (h - timeline_h).abs() > 0.5 {
                new_h = Some(h);
            }
        }
        // the thread: hovered in `line_control`, dragged in the accent
        let g = gap_rect(split.fraction);
        let dragging = down && origin.is_some_and(|o| gap_rect(before.iter().find(|(k, _)| *k == i).map_or(split.fraction, |(_, f)| *f)).expand(2.0).contains(o)) || (down && moved);
        let hovered = pointer.is_some_and(|p| g.expand(1.0).contains(p)) || test_hover == Some(i);
        if dragging || (hovered && !down) {
            let inset = look.radius_card as f32;
            let thread = if horizontal {
                egui::Rect::from_center_size(egui::pos2(g.center().x, rect.center().y), egui::vec2(2.0, (rect.height() - 2.0 * inset).max(8.0)))
            } else {
                egui::Rect::from_center_size(egui::pos2(rect.center().x, g.center().y), egui::vec2((rect.width() - 2.0 * inset).max(8.0), 2.0))
            };
            ui.painter().rect_filled(thread, egui::CornerRadius::same(1), if dragging { look.pal.accent } else { look.pal.line_control });
        }
    }
    new_h
}

/// A leaf holding the timeline alone: no tab bar, the height of its card (`height`, 40 px at
/// least, Gear) plus half a gap.
/// A single image (no sequence): the timeline's card is not there at all, the card above (or
/// below) takes its room; a sequence again: it comes back where it was, at its height, in the
/// same frame (nothing else moves). Only a timeline alone in its card, split from another.
fn hide_timeline(dock: &mut egui_dock::DockState<Tab>, hide: bool, hidden: &mut Option<(usize, bool)>, height: f32) {
    use egui_dock::{Node, NodeIndex};
    let tree = dock.main_surface_mut();
    let timeline = (0..tree.len()).find(|&k| matches!(&tree[NodeIndex(k)], Node::Leaf(l) if l.tabs == [Tab::Timeline]));
    if hide {
        if hidden.is_some() {
            return;
        }
        let Some(k) = timeline else { return };
        let Some(parent) = NodeIndex(k).parent() else { return };
        if !matches!(tree[parent], Node::Vertical(_)) {
            return;
        }
        let below = NodeIndex(k) == parent.right();
        tree.remove_leaf(NodeIndex(k));
        *hidden = Some((parent.0, below));
    } else if let Some((p, below)) = hidden.take() {
        if timeline.is_some() {
            return;
        }
        // its neighbour moved up to the parent's place; else (the layout changed) the viewer's card
        let at = if p < tree.len() && !matches!(tree[NodeIndex(p)], Node::Empty) {
            NodeIndex(p)
        } else if let Some(k) = (0..tree.len()).find(|&k| matches!(&tree[NodeIndex(k)], Node::Leaf(l) if l.tabs.contains(&Tab::Viewer))) {
            NodeIndex(k)
        } else {
            return;
        };
        // its height right away: the split's own size is only known once laid out
        let h = tree[at].rect().map_or(0.0, |r| r.height());
        let want = height.max(40.0) + crate::gear_theme::look().gap * 0.5;
        let share = if h > want + 60.0 { want / h } else { 0.2 };
        if below {
            tree.split_below(at, 1.0 - share, vec![Tab::Timeline]);
        } else {
            tree.split_above(at, share, vec![Tab::Timeline]);
        }
    }
}

fn fit_timeline(dock: &mut egui_dock::DockState<Tab>, height: f32) {
    use egui_dock::{Node, NodeIndex};
    let half_gap = crate::gear_theme::look().gap * 0.5;
    let tree = dock.main_surface_mut();
    let only = |n: &Node<Tab>| n.tabs().is_some_and(|t| t == [Tab::Timeline]);
    for i in 0..tree.len() {
        if let Node::Leaf(leaf) = &mut tree[NodeIndex(i)] {
            let alone = leaf.tabs == [Tab::Timeline];
            leaf.tab_bar_hidden = alone;
        }
    }
    for i in 0..tree.len() {
        let (top, bottom) = (NodeIndex(i).left(), NodeIndex(i).right());
        if bottom.0 >= tree.len() {
            continue;
        }
        let (top_t, bottom_t) = (only(&tree[top]), only(&tree[bottom]));
        if let Node::Vertical(split) = &mut tree[NodeIndex(i)] {
            let h = split.rect.height();
            let want = height.max(40.0) + half_gap;
            if h > want + 60.0 {
                if bottom_t && !top_t {
                    split.fraction = 1.0 - want / h;
                } else if top_t && !bottom_t {
                    split.fraction = want / h;
                }
            }
        }
    }
}

/// None: the standard layout, and nothing kept (a window opened behind the others).
fn layout_path() -> Option<PathBuf> {
    if !background::keeps_layout() {
        return None;
    }
    Some(adam_core::platform::config_dir().join("layout.ron"))
}

/// Layout of the last session (workspace), otherwise "Compositing".
fn load_layout() -> Workspace {
    let s = layout_path().and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
    if let Ok(ws) = ron::from_str::<Workspace>(&s) {
        return ws;
    }
    match ron::from_str::<egui_dock::DockState<Tab>>(&s) {
        Ok(dock) => Workspace { name: BUILTIN_WORKSPACES[0].into(), dock, detached: Vec::new() },
        Err(_) => builtin_workspace(BUILTIN_WORKSPACES[0]).unwrap(),
    }
}

/// Workspace action (deferred until after the tabs are drawn, during which
/// the layout is taken out of App).
pub enum WsAction {
    Apply(String),
    Save(String),
    Delete(String),
}

/// What a card's header button asks.
#[derive(Clone, Copy)]
enum CardAction {
    Detach,
    Maximize,
    Close,
}

/// The main window's handle (Windows; 0 elsewhere or unknown).
fn main_window_handle(frame: &eframe::Frame) -> isize {
    #[cfg(windows)]
    {
        use raw_window_handle::{HasWindowHandle, RawWindowHandle};
        if let Ok(h) = frame.window_handle() {
            if let RawWindowHandle::Win32(w) = h.as_raw() {
                return w.hwnd.get();
            }
        }
        0
    }
    #[cfg(not(windows))]
    {
        let _ = frame;
        0
    }
}

/// Gives this program's window titled `title` the main window as its owner, once (Windows): an
/// owned window stays above its owner and is minimised and brought back with it. Returns the
/// window's handle when found.
fn own_window(main: isize, title: &str) -> Option<isize> {
    #[cfg(windows)]
    {
        use windows::core::HSTRING;
        use windows::Win32::Foundation::HWND;
        use windows::Win32::System::Threading::GetCurrentProcessId;
        use windows::Win32::UI::WindowsAndMessaging::{FindWindowExW, GetWindowLongPtrW, GetWindowThreadProcessId, SetWindowLongPtrW, GWLP_HWNDPARENT};
        if main == 0 {
            return None;
        }
        let name = HSTRING::from(title);
        // SAFETY: plain window queries; the owner is set on a window of this program only
        unsafe {
            let me = GetCurrentProcessId();
            let mut h = HWND::default();
            loop {
                h = FindWindowExW(None, Some(h), None, &name).ok()?;
                let mut pid = 0u32;
                GetWindowThreadProcessId(h, Some(&mut pid));
                if pid == me && h.0 as isize != main {
                    break;
                }
            }
            if GetWindowLongPtrW(h, GWLP_HWNDPARENT) != main {
                SetWindowLongPtrW(h, GWLP_HWNDPARENT, main);
            }
            Some(h.0 as isize)
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (main, title);
        None
    }
}

/// Where a window dropped at `p` over panel `r` (window points) goes: the middle (a tab of the
/// panel, None) or one of its sides, the outer quarter nearest to `p`; with the rectangle it
/// will take, to light up.
fn dock_zone(r: egui::Rect, p: egui::Pos2) -> (Option<egui_dock::Split>, egui::Rect) {
    use egui_dock::Split;
    let (u, v) = ((p.x - r.left()) / r.width().max(1.0), (p.y - r.top()) / r.height().max(1.0));
    let edges = [(u, Split::Left), (1.0 - u, Split::Right), (v, Split::Above), (1.0 - v, Split::Below)];
    let (d, side) = edges.into_iter().fold((f32::MAX, Split::Left), |a, b| if b.0 < a.0 { b } else { a });
    if d > 0.25 {
        return (None, r);
    }
    let half = match side {
        Split::Left => egui::Rect::from_min_max(r.min, egui::pos2(r.center().x, r.max.y)),
        Split::Right => egui::Rect::from_min_max(egui::pos2(r.center().x, r.min.y), r.max),
        Split::Above => egui::Rect::from_min_max(r.min, egui::pos2(r.max.x, r.center().y)),
        Split::Below => egui::Rect::from_min_max(egui::pos2(r.min.x, r.center().y), r.max),
    };
    (Some(side), half)
}

/// The left mouse button held, asked to the system (a window moved by its title bar gives egui
/// no pointer events); false elsewhere than on Windows.
fn os_left_down() -> bool {
    #[cfg(windows)]
    {
        use windows::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_LBUTTON};
        // SAFETY: plain query of the mouse button state, no pointer involved
        let s = unsafe { GetAsyncKeyState(VK_LBUTTON.0 as i32) };
        s as u16 & 0x8000 != 0
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// The mouse cursor on screen, in points (as viewports' outer rectangles), asked to the system;
/// None elsewhere than on Windows.
fn os_cursor_screen(ctx: &egui::Context) -> Option<egui::Pos2> {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::POINT;
        use windows::Win32::UI::WindowsAndMessaging::GetCursorPos;
        let mut p = POINT::default();
        // SAFETY: GetCursorPos only writes the POINT it is given
        unsafe { GetCursorPos(&mut p) }.ok()?;
        let ppp = ctx.input(|i| i.pixels_per_point);
        Some(egui::pos2(p.x as f32 / ppp, p.y as f32 / ppp))
    }
    #[cfg(not(windows))]
    {
        let _ = ctx;
        None
    }
}

/// Detached window: its panels and its position on screen (x, y, width, height). `tab` is its
/// key (the window's identity, one of its panels); `dock` holds them all when the window is a
/// group (tabs, side by side…), None for `tab` alone (and older saved workspaces).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Detached {
    pub tab: Tab,
    pub rect: [f32; 4],
    #[serde(default)]
    pub dock: Option<egui_dock::DockState<Tab>>,
}

impl Detached {
    pub fn new(tab: Tab, rect: [f32; 4]) -> Self {
        Detached { tab, rect, dock: None }
    }

    /// Does this window hold `t`?
    pub fn has(&self, t: Tab) -> bool {
        match &self.dock {
            Some(d) => d.find_tab(&t).is_some(),
            None => self.tab == t,
        }
    }

    /// Its panels, in order.
    pub fn tabs(&self) -> Vec<Tab> {
        match &self.dock {
            Some(d) => d.iter_all_tabs().map(|(_, t)| *t).collect(),
            None => vec![self.tab],
        }
    }

    /// Its title: Gear Comp and its panels' names.
    pub fn title(&self) -> String {
        format!("Gear Comp — {}", self.tabs().iter().map(|t| t.label().to_string()).collect::<Vec<_>>().join(", "))
    }

    /// Its panels' layout (made for `tab` alone the first time).
    fn dock_mut(&mut self) -> &mut egui_dock::DockState<Tab> {
        let k = self.tab;
        self.dock.get_or_insert_with(|| egui_dock::DockState::new(vec![k]))
    }
}

/// Workspace: a named layout, with its detached windows.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct Workspace {
    pub name: String,
    pub dock: egui_dock::DockState<Tab>,
    #[serde(default)]
    pub detached: Vec<Detached>,
}

pub const BUILTIN_WORKSPACES: [&str; 7] = ["Compositing", "Photo", "Node Graph", "Review", "Animation", "Assistant", "Roro_singlescreen"];

/// Displayed name of a workspace (presets are translated).
pub fn workspace_label(name: &str) -> String {
    match BUILTIN_WORKSPACES.iter().find(|b| **b == name) {
        Some(b) => t(b).to_string(),
        None => name.to_string(),
    }
}

/// Preset workspaces: Compositing (viewer, graph below, properties on the right), Photo (large
/// viewer, histogram and properties / graph on the right), Graph (large graph at the top), Review
/// (viewer and histogram), Assistant (viewer, graph below, the assistant on the right, properties
/// in a tab next to it), Roro_singlescreen (the team's one-screen layout: the viewer on the left
/// half, full height; on the right a band of histogram above the graph, properties beside it).
fn builtin_workspace(name: &str) -> Option<Workspace> {
    use egui_dock::{DockState, NodeIndex};
    let dock = match name {
        "Compositing" => default_layout(),
        "Photo" => {
            let mut d = DockState::new(vec![Tab::Viewer]);
            let s = d.main_surface_mut();
            let [_, right] = s.split_right(NodeIndex::root(), 0.74, vec![Tab::Properties, Tab::Graph]);
            s.split_above(right, 0.24, vec![Tab::Histogram]);
            d
        }
        "Node Graph" => {
            let mut d = DockState::new(vec![Tab::Graph]);
            let s = d.main_surface_mut();
            let [_, bottom] = s.split_below(NodeIndex::root(), 0.58, vec![Tab::Viewer]);
            s.split_right(bottom, 0.65, vec![Tab::Properties, Tab::Histogram]);
            d
        }
        "Animation" => {
            // viewer at the top, curves below (Dope Sheet and graph in tabs), properties on the right
            let mut d = DockState::new(vec![Tab::Viewer]);
            let s = d.main_surface_mut();
            let [left, _] = s.split_right(NodeIndex::root(), 0.76, vec![Tab::Properties]);
            s.split_below(left, 0.5, vec![Tab::Curves, Tab::DopeSheet, Tab::Graph]);
            d
        }
        "Assistant" => {
            let mut d = DockState::new(vec![Tab::Viewer]);
            let s = d.main_surface_mut();
            let [left, _] = s.split_right(NodeIndex::root(), 0.7, vec![Tab::Properties]);
            s.split_below(left, 0.6, vec![Tab::Graph, Tab::ScriptEditor]);
            d
        }
        "Roro_singlescreen" => {
            let mut d = DockState::new(vec![Tab::Viewer]);
            let s = d.main_surface_mut();
            let [_, right] = s.split_right(NodeIndex::root(), 0.5, vec![Tab::Graph]);
            let [graph, _] = s.split_above(right, 0.12, vec![Tab::Histogram]);
            s.split_right(graph, 0.6, vec![Tab::Properties]);
            d
        }
        "Review" => {
            let mut d = DockState::new(vec![Tab::Viewer]);
            let s = d.main_surface_mut();
            let [_, right] = s.split_right(NodeIndex::root(), 0.80, vec![Tab::Histogram]);
            s.split_below(right, 0.3, vec![Tab::Scopes]);
            d
        }
        _ => return None,
    };
    let mut dock = dock;
    add_timeline(&mut dock);
    Some(Workspace { name: name.into(), dock, detached: Vec::new() })
}

fn workspaces_path() -> Option<PathBuf> {
    Some(adam_core::platform::config_dir().join("workspaces.ron"))
}

/// Set when the workspaces' file was there but could not be read (nor moved aside): saving would
/// write the list read as empty over the user's.
static WORKSPACES_HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The trouble met reading the workspaces' file, until the window has said it.
static WORKSPACES_TROUBLE: std::sync::Mutex<Option<prefs::Trouble>> = std::sync::Mutex::new(None);

/// The user's workspaces. A file that cannot be read is set aside as `workspaces.bad.ron`, as the
/// preferences are, instead of being read as an empty list that the next save wrote over it.
fn load_user_workspaces() -> Vec<Workspace> {
    workspaces_path().map(|p| load_user_workspaces_from(&p)).unwrap_or_default()
}

fn load_user_workspaces_from(p: &Path) -> Vec<Workspace> {
    let (v, trouble) = prefs::read_ron_or_set_aside::<Vec<Workspace>>(p);
    match &trouble {
        Some(prefs::Trouble::SetAside(bad)) => {
            adam_core::session_log::line("settings", &format!("{} could not be read: kept as {}", p.display(), bad.display()))
        }
        Some(prefs::Trouble::NotRead(why)) => {
            WORKSPACES_HELD.store(true, std::sync::atomic::Ordering::Relaxed);
            adam_core::session_log::line("settings", &format!("{} could not be read ({why}): nothing saved over it in this session", p.display()));
        }
        None => {}
    }
    if let (Some(tr), Ok(mut slot)) = (trouble, WORKSPACES_TROUBLE.lock()) {
        *slot = Some(tr);
    }
    v
}

/// The line the window shows once when the saved workspaces could not be read (None otherwise,
/// and after the first call): where the copy is, or that new workspaces are not saved.
fn workspaces_notice() -> Option<String> {
    let trouble = WORKSPACES_TROUBLE.lock().ok()?.take()?;
    Some(match trouble {
        prefs::Trouble::SetAside(bad) => fill(
            t("Saved workspaces could not be read: kept as {}"),
            &[&bad.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()],
        ),
        prefs::Trouble::NotRead(why) => fill(t("Saved workspaces could not be read ({}): workspaces are not saved in this session"), &[&why]),
    })
}

fn save_user_workspaces(v: &[Workspace]) {
    if WORKSPACES_HELD.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    if let (Some(p), Ok(s)) = (workspaces_path(), ron::ser::to_string_pretty(v, Default::default())) {
        let _ = prefs::write_atomic(&p, s);
    }
}

struct Tabs<'a> {
    app: &'a mut App,
    /// Drawn in a detached window (its key), None in the main window.
    in_window: Option<Tab>,
}

impl egui_dock::TabViewer for Tabs<'_> {
    type Tab = Tab;

    /// Properties: the node's block 14 px from the card's edges, left and right.
    fn tab_style_override(&self, tab: &Tab, global: &egui_dock::TabStyle) -> Option<egui_dock::TabStyle> {
        match tab {
            Tab::Properties => {
                let mut s = global.clone();
                // the node's block as far from the card's left edge as from its right one, where the
                // scroll bar's gutter keeps 13 px and the card's rim 1 (gutter.rs). It was 26: the
                // block has had its own stripe and inset since, and sat twice as far on the left
                s.tab_body.inner_margin.left = 14;
                // the right side is the scroll bar's gutter (gutter.rs, 12 px)
                s.tab_body.inner_margin.right = 0;
                Some(s)
            }
            // the timeline: one line in a card of 40 px, rounded all round (its tab bar is hidden)
            Tab::Timeline => {
                let mut s = global.clone();
                s.tab_body.inner_margin = egui::Margin { left: 4, right: 12, top: 0, bottom: 0 };
                s.tab_body.corner_radius = egui::CornerRadius::same(crate::gear_theme::look().radius_card.min(20));
                Some(s)
            }
            _ => None,
        }
    }

    fn id(&mut self, tab: &mut Tab) -> egui::Id {
        egui::Id::new(("adam_tab", *tab))
    }

    fn title(&mut self, tab: &mut Tab) -> egui::WidgetText {
        tab.label().into()
    }

    // the tab's button, for the assistant to point at
    fn on_tab_button(&mut self, tab: &mut Tab, response: &egui::Response) {
        guide_ui::mark(&response.ctx, response.layer_id, &tab.label(), response.rect);
    }

    // each window manages its own space (the viewer and the graph take the whole area; the
    // properties have their own scrolling)
    fn scroll_bars(&self, _tab: &Tab) -> [bool; 2] {
        [false, false]
    }

    // right-click on the tab: move it out into its own Windows window (2nd screen), or put another
    // window into this slot
    fn context_menu(&mut self, ui: &mut egui::Ui, tab: &mut Tab, path: egui_dock::NodePath) {
        if crate::guide_ui::button(ui, "⧉ Separate window (second screen)").clicked() {
            self.app.detach_request = Some(*tab);
            ui.close();
        }
        // a viewer's panel: another viewer, or this one removed
        if let Some(k) = viewers::viewer_of_tab(*tab) {
            if ui.add(egui::Button::new(t("New viewer")).shortcut_text(crate::shortcuts::menu_label(crate::shortcuts::Act::NewViewer))).clicked() {
                self.app.new_viewer();
                ui.close();
            }
            if ui.add_enabled(self.app.engine.graph.viewer_count() > 1, egui::Button::new(t("Remove this viewer"))).clicked() {
                self.app.remove_viewer(k);
                ui.close();
            }
        }
        ui.separator();
        ui.weak(t("Add to this group:"));
        if self.app.window_choices(ui, path, Some(*tab)) {
            self.app.dock_add_in = self.in_window;
        }
    }

    // + button at the end of the tab bar: windows to put here
    fn add_popup(&mut self, ui: &mut egui::Ui, path: egui_dock::NodePath) {
        ui.set_min_width(220.0);
        if self.app.window_choices(ui, path, None) {
            self.app.dock_add_in = self.in_window;
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Tab) {
        match tab {
            Tab::Viewer => self.app.viewer_panel(ui, 0),
            Tab::ExtraViewer(k) => self.app.viewer_panel(ui, *k as usize),
            Tab::Graph => self.app.graph_tab(ui),
            Tab::Properties => self.app.props_tab(ui),
            Tab::Histogram => self.app.hist_tab(ui),
            Tab::Scopes => self.app.scopes_tab(ui),
            Tab::Curves => self.app.curves_tab(ui),
            Tab::DopeSheet => self.app.dopesheet_tab(ui),
            Tab::LightMixer => self.app.lightmix_tab(ui),
            Tab::Assistant => self.app.assistant_tab(ui),
            Tab::ScriptEditor => self.app.script_editor_tab(ui),
            Tab::Renders => self.app.render_queue.ui(ui),
            Tab::Timeline => self.app.timeline_tab(ui),
            Tab::Script(k) => self.app.script_panel_tab(ui, *k),
            Tab::Addon(_) => self.app.addon_panel_tab(ui, *tab),
        }
    }
}

/// One frame of a test interface. Its texture changes (the font atlas) have no renderer to go
/// to: dropped, as egui asks.
#[cfg(test)]
pub(crate) fn test_frame(ctx: &egui::Context, raw: egui::RawInput, ui: impl FnMut(&mut egui::Ui)) -> egui::FullOutput {
    let mut out = ctx.run_ui(raw, ui);
    out.textures_delta.clear();
    out
}

#[cfg(test)]
mod read_ahead_tests {
    use super::{read_ahead, read_ahead_order};

    #[test]
    fn only_a_paused_zero_budget_seek_limits_urgent_decodes() {
        assert_eq!(read_ahead(false, 0, || false), (1, false));
        assert_eq!(read_ahead(false, 0, || true), (1, true));
        // A playback or RAM read-ahead still needs the range even without a mirror.
        assert_eq!(read_ahead(true, 0, || false), (48, true));
        assert_eq!(read_ahead(false, 1 << 30, || false), (48, true));
        assert_eq!(read_ahead(true, 1 << 30, || true), (48, true));
    }

    /// The read-ahead's list follows playback from the current frame and wraps round, as
    /// before, and stops at READ_AHEAD_LIST frames on a long range (two billion frames built
    /// a list of 8 GB on each frame change).
    #[test]
    fn the_list_is_in_playing_order_and_bounded() {
        assert_eq!(read_ahead_order(3, 1, (1, 5)), vec![3, 4, 5, 1, 2]);
        assert_eq!(read_ahead_order(3, -1, (1, 5)), vec![3, 2, 1, 5, 4]);
        let long = read_ahead_order(10, 1, (1, 2_000_000_000));
        assert_eq!(long.len(), super::READ_AHEAD_LIST);
        assert_eq!(&long[..3], &[10, 11, 12]);
        let wide = read_ahead_order(0, -1, (i32::MIN, i32::MAX));
        assert_eq!(&wide[..2], &[0, -1]);
    }
}

#[cfg(test)]
mod stroke_tests {
    use super::extend_stroke;

    /// A stroke's next point is kept when far enough from the last one; a stroke without any
    /// point yet (emptied meanwhile, by an undo say) takes nothing and does not stop the program.
    #[test]
    fn a_stroke_grows_by_distant_points_and_an_empty_one_is_left_alone() {
        let mut pts = vec![[0.0, 0.0]];
        extend_stroke(&mut pts, [0.1, 0.0], 10.0);
        assert_eq!(pts.len(), 1, "closer than 5 % of the radius");
        extend_stroke(&mut pts, [3.0, 0.0], 10.0);
        assert_eq!(pts, vec![[0.0, 0.0], [3.0, 0.0]]);
        let mut empty: Vec<[f32; 2]> = Vec::new();
        extend_stroke(&mut empty, [3.0, 0.0], 10.0);
        assert!(empty.is_empty());
    }
}

#[cfg(test)]
mod history_key_tests {
    use super::history_keys_allowed;

    /// Undo and redo wait while a mouse button is held (a knob, a node or a stroke being
    /// dragged), and work again once it is released.
    #[test]
    fn no_undo_in_the_middle_of_a_drag() {
        let ctx = egui::Context::default();
        let at = egui::pos2(10.0, 10.0);
        let button =
            |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE };
        let mut allowed = Vec::new();
        for events in [
            vec![egui::Event::PointerMoved(at)],
            vec![button(true)],
            vec![egui::Event::PointerMoved(egui::pos2(30.0, 10.0))],
            vec![button(false)],
            vec![],
        ] {
            let _ = crate::test_frame(&ctx, egui::RawInput { events, ..Default::default() }, |ui| allowed.push(ui.input(history_keys_allowed)));
        }
        assert_eq!(allowed, vec![true, false, false, true, true]);
    }
}

#[cfg(test)]
mod start_scene_tests {
    use super::missing_start_scene;
    use std::path::Path;

    /// A scene asked for at start whose file is not there is said missing (the window then
    /// starts Untitled); one that is there, and the path an image's scene would be saved to,
    /// are not.
    #[test]
    fn a_missing_scene_asked_for_is_told_apart() {
        let dir = std::env::temp_dir().join(format!("adam_start_scene_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let there = dir.join("shot.adam");
        std::fs::write(&there, "()").unwrap();
        let gone = dir.join("gone.adam");
        assert_eq!(missing_start_scene(Some(&gone), true), Some(gone.as_path()));
        assert_eq!(missing_start_scene(Some(&there), true), None);
        assert_eq!(missing_start_scene(Some(Path::new(&dir.join("plate.exr.adam.ron"))), false), None);
        assert_eq!(missing_start_scene(None, true), None);
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod wait_tests {
    use super::{wait_for, Waited};

    /// An answer is taken when it is there; none is waited for until the limit, then given up;
    /// a thread gone without answering is given up at once.
    #[test]
    fn a_disk_that_does_not_answer_is_given_up() {
        let (tx, rx) = std::sync::mpsc::channel::<u8>();
        assert!(matches!(wait_for(&rx, 10.0, 11.0, 30.0), Waited::Wait));
        assert!(matches!(wait_for(&rx, 10.0, 39.0, 30.0), Waited::Wait));
        assert!(matches!(wait_for(&rx, 10.0, 41.0, 30.0), Waited::GiveUp));
        tx.send(7).unwrap();
        assert!(matches!(wait_for(&rx, 10.0, 11.0, 30.0), Waited::Done(7)));
        drop(tx);
        assert!(matches!(wait_for(&rx, 10.0, 11.0, 30.0), Waited::GiveUp));
    }
}

#[cfg(test)]
mod workspaces_file_tests {
    use super::{load_user_workspaces_from, workspaces_notice};
    use crate::i18n::{fill, t};

    /// A damaged workspaces' file is kept aside and said once at startup; a missing one says
    /// nothing.
    #[test]
    fn an_unreadable_workspaces_file_is_said_once() {
        let dir = std::env::temp_dir().join(format!("adam_workspaces_notice_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("workspaces.ron");
        assert!(load_user_workspaces_from(&p).is_empty());
        assert_eq!(workspaces_notice(), None);
        std::fs::write(&p, "[(name: \"Mine\", dock: ").unwrap();
        assert!(load_user_workspaces_from(&p).is_empty());
        assert_eq!(workspaces_notice(), Some(fill(t("Saved workspaces could not be read: kept as {}"), &[&"workspaces.bad.ron"])));
        assert_eq!(workspaces_notice(), None);
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod zoom_label_tests {
    use super::zoom_label;

    #[test]
    fn the_empty_viewer_shows_a_dash_not_a_zoom() {
        // nothing viewed counts as one pixel: fitted to a 583 px view, the scale is 1 / 583
        assert_eq!(zoom_label(1.0 / 583.0, false), "–");
        assert_eq!(zoom_label(1.0, true), "100 %");
        assert_eq!(zoom_label(4.0, true), "25 %");
        assert_eq!(zoom_label(0.25, true), "400 %");
    }
}

#[cfg(test)]
mod drag_step_tests {
    use super::drag_step;

    /// The virtual slider moves a 0..1 setting by a hundredth every 8 px (it moved by 1 at once),
    /// a 0..4 one by 0.05, a 0..1000 one by 10, an integer one by 1 at least.
    #[test]
    fn the_step_follows_the_bar() {
        assert_eq!(drag_step(1.0, false), 0.01);
        assert!((drag_step(4.0, false) - 0.05).abs() < 1e-6);
        assert!((drag_step(1000.0, false) - 10.0).abs() < 1e-3);
        assert_eq!(drag_step(16.0, true), 1.0);
        assert_eq!(drag_step(500.0, true), 5.0);
    }
}

#[cfg(test)]
mod anim_click_tests {
    use super::*;

    /// Replays the gesture: Alt + click on a knob label at frame 10, timeline at 30,
    /// Alt + click again: two keys expected.
    #[test]
    fn deux_cles_par_alt_clic() {
        let ctx = egui::Context::default();
        let mut g = adam_engine::Graph::default();
        let id = g.add("C", NodeKind::Chromatic(Box::default()), vec![None, None], [0.0, 0.0]);
        let run = |g: &mut adam_engine::Graph, events: Vec<egui::Event>, mods: egui::Modifiers| -> egui::Rect {
            let f = g.frame as f32;
            g.apply_anim(f);
            let mut ev = vec![egui::Event::ModifiersChanged(mods)];
            ev.extend(events);
            let mut raw = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0))), events: ev, ..Default::default() };
            raw.time = Some(ctx.input(|i| i.time) + 0.1);
            let mut rect = egui::Rect::NOTHING;
            let _ = crate::test_frame(&ctx, raw, |ui| {
                {
                    let probe = crate::anim_ui::begin(g, Some(id));
                    let NodeKind::Chromatic(cp) = &mut g.get_mut(id).unwrap().kind else { panic!() };
                    let r = knob(ui, &mut cp.amount, 0.0..=1.0, "amount", 0.1);
                    let _ = probe;
                    rect = r.rect;
                    crate::anim_ui::end(g);
                }
            });
            rect
        };
        let none = egui::Modifiers::NONE;
        let alt = egui::Modifiers { alt: true, ..Default::default() };
        let r = run(&mut g, vec![], none);
        run(&mut g, vec![], none);
        let p = egui::pos2(r.left() + 20.0, r.center().y);
        let click = |g: &mut adam_engine::Graph| {
            run(g, vec![egui::Event::PointerMoved(p)], alt);
            run(g, vec![egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: true, modifiers: alt }], alt);
            run(g, vec![egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: false, modifiers: alt }], alt);
            run(g, vec![], none);
        };
        g.frame = 10;
        click(&mut g);
        let keys = |g: &adam_engine::Graph| g.get(id).unwrap().anim.get("/kind/Chromatic/amount").map(|c| c.keys.iter().map(|k| k.frame).collect::<Vec<_>>()).unwrap_or_default();
        assert_eq!(keys(&g), vec![10.0], "first key");
        g.frame = 30;
        run(&mut g, vec![], none);
        click(&mut g);
        assert_eq!(keys(&g), vec![10.0, 30.0], "second key");
    }
}

/// A shape made by the Mask's selection tools (rectangle, ellipse, lasso).
fn is_marquee(s: &adam_engine::RotoShape) -> bool {
    s.name.starts_with("Selection ")
}

/// The Mask shape of a selection dragged with `tool` (3 rectangle, 4 ellipse in the rectangle,
/// 5 lasso through the points), image pixels; None when too small (a click).
fn marquee_shape(tool: u8, pts: &[[f32; 2]], subtract: bool) -> Option<adam_engine::RotoShape> {
    use adam_engine::{RotoPoint, RotoShape};
    let pt = |p: [f32; 2], tin: [f32; 2], tout: [f32; 2]| RotoPoint { p, tin, tout, ..Default::default() };
    let points = if tool == 5 {
        if pts.len() < 3 {
            return None;
        }
        pts.iter().map(|&p| pt(p, [0.0; 2], [0.0; 2])).collect()
    } else {
        let (a, b) = (pts.first()?, pts.last()?);
        let (x0, y0, x1, y1) = (a[0].min(b[0]), a[1].min(b[1]), a[0].max(b[0]), a[1].max(b[1]));
        if x1 - x0 < 1.0 || y1 - y0 < 1.0 {
            return None;
        }
        if tool == 4 {
            // four Bézier quarters (handles 0.5523 of the radius)
            let (cx, cy, rx, ry) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0, (x1 - x0) / 2.0, (y1 - y0) / 2.0);
            let k = 0.552_284_8;
            vec![
                pt([cx, y0], [-rx * k, 0.0], [rx * k, 0.0]),
                pt([x1, cy], [0.0, -ry * k], [0.0, ry * k]),
                pt([cx, y1], [rx * k, 0.0], [-rx * k, 0.0]),
                pt([x0, cy], [0.0, ry * k], [0.0, -ry * k]),
            ]
        } else {
            [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(|p| pt(p, [0.0; 2], [0.0; 2])).to_vec()
        }
    };
    Some(RotoShape { points, closed: true, subtract, ..Default::default() })
}

/// The viewer's layer menu: rgba pinned at the top, outside the scrolled list (always in
/// reach, whatever layer the list scrolls to); then the node's own layers (`own`: a Render3D's
/// passes), then those coming from its input, with a scroll bar always shown.
fn layer_menu(ui: &mut egui::Ui, cur: &mut String, layers: &[adam_engine::LayerDesc], own: impl Fn(&adam_engine::LayerDesc) -> bool) {
    let pinned: Vec<&adam_engine::LayerDesc> = layers.iter().filter(|l| l.name == RGBA).collect();
    let (first, rest): (Vec<&adam_engine::LayerDesc>, Vec<&adam_engine::LayerDesc>) = layers.iter().filter(|l| l.name != RGBA).partition(|l| own(l));
    let item = |l: &adam_engine::LayerDesc| format!("{} [{}]", l.name, l.channels.join(","));
    crate::combo::show(ui, egui::ComboBox::from_id_salt("layer").selected_text(cur.as_str()).height(4000.0), |ui| {
        for l in &pinned {
            crate::combo::value(ui, cur, l.name.clone(), item(l));
        }
        if first.is_empty() && rest.is_empty() {
            return;
        }
        ui.separator();
        egui::ScrollArea::vertical().id_salt("layer_list").max_height(460.0).scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysVisible).show_gutter(ui, |ui| {
            for l in &first {
                crate::combo::value(ui, cur, l.name.clone(), item(l));
            }
            if !first.is_empty() && !rest.is_empty() {
                ui.separator();
            }
            for l in &rest {
                crate::combo::value(ui, cur, l.name.clone(), item(l));
            }
        });
    });
}

#[cfg(test)]
mod marquee_tests {
    use super::*;

    /// The selection tools' shapes: the rectangle dragged either way, the ellipse's outline
    /// on the ellipse, a lasso through its points; a click gives nothing.
    #[test]
    fn formes_de_selection() {
        let r = marquee_shape(3, &[[50.0, 80.0], [10.0, 20.0]], false).unwrap();
        assert_eq!(r.points.iter().map(|p| p.p).collect::<Vec<_>>(), vec![[10.0, 20.0], [50.0, 20.0], [50.0, 80.0], [10.0, 80.0]]);
        assert!(r.closed && !r.subtract);
        let e = marquee_shape(4, &[[0.0, 0.0], [200.0, 100.0]], true).unwrap();
        assert!(e.subtract);
        for q in e.polyline() {
            let d = ((q[0] - 100.0) / 100.0).powi(2) + ((q[1] - 50.0) / 50.0).powi(2);
            assert!((d - 1.0).abs() < 0.01, "{q:?}");
        }
        assert_eq!(marquee_shape(5, &[[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0]], false).unwrap().points.len(), 4);
        assert!(marquee_shape(5, &[[0.0, 0.0], [5.0, 0.0]], false).is_none());
        assert!(marquee_shape(3, &[[7.0, 7.0], [7.3, 7.2]], false).is_none());
        let mut s = r.clone();
        s.name = "Selection 1".into();
        assert!(is_marquee(&s) && !is_marquee(&r));
    }
}

#[cfg(test)]
mod layer_menu_tests {
    use super::*;

    /// A long list (a Karma render in bg): open, take the last pass, open again: rgba is
    /// drawn and visible on screen, the menu at the top of the screen or at the bottom (list
    /// opening upwards).
    #[test]
    fn rgba_toujours_visible() {
        for low in [false, true] {
            rgba_visible(low);
        }
    }

    fn rgba_visible(low: bool) {
        let ctx = egui::Context::default();
        let mut layers = vec![adam_engine::LayerDesc { name: RGBA.into(), channels: vec!["R".into(), "G".into(), "B".into(), "A".into()], float: false }];
        layers.extend((0..40).map(|k| adam_engine::LayerDesc { name: format!("karma{k}"), channels: vec!["R".into()], float: true }));
        layers.extend(["depth", "P", "N", "forward"].map(|n| adam_engine::LayerDesc { name: n.into(), channels: vec!["x".into()], float: true }));
        let own = |l: &adam_engine::LayerDesc| adam_engine::geo3d::r3_pass(&l.name).is_some();
        let mut cur = RGBA.to_string();
        let shown = std::cell::RefCell::new(Vec::<(String, egui::Rect)>::new());
        let mut combo = egui::Rect::NOTHING;
        let mut frame = |ev: Vec<egui::Event>, cur: &mut String, combo: &mut egui::Rect| {
            let mut raw = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 900.0))), events: ev, ..Default::default() };
            raw.time = Some(ctx.input(|i| i.time) + 0.1);
            let out = crate::test_frame(&ctx, raw, |ui| {
                if low {
                    ui.add_space(850.0);
                }
                ui.horizontal(|ui| {
                    layer_menu(ui, cur, &layers, own);
                    *combo = ui.min_rect();
                });
            });
            // the texts actually painted on screen (clipped shapes dropped)
            let mut v = Vec::new();
            for s in &out.shapes {
                if let egui::epaint::Shape::Text(t) = &s.shape {
                    let r = t.visual_bounding_rect();
                    if s.clip_rect.intersect(r).area() > 0.5 * r.area() {
                        v.push((t.galley.text().to_string(), r));
                    }
                }
            }
            *shown.borrow_mut() = v;
        };
        let click = |p: egui::Pos2| {
            vec![
                egui::Event::PointerMoved(p),
                egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() },
                egui::Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() },
            ]
        };
        frame(vec![], &mut cur, &mut combo);
        let c = combo.center();
        frame(click(c), &mut cur, &mut combo);
        frame(vec![], &mut cur, &mut combo);
        let fwd = shown.borrow().iter().find(|t| t.0.starts_with("forward")).expect("forward visible").1.center();
        frame(click(fwd), &mut cur, &mut combo);
        frame(vec![], &mut cur, &mut combo);
        assert_eq!(cur, "forward");
        frame(click(c), &mut cur, &mut combo);
        frame(vec![], &mut cur, &mut combo);
        frame(vec![], &mut cur, &mut combo);
        let s = shown.borrow();
        assert!(s.iter().any(|t| t.0.starts_with("rgba [")), "low {low}: rgba invisible: {:?}", s.iter().map(|t| &t.0).collect::<Vec<_>>());
        drop(s);
        // and taking it back works
        let rg = shown.borrow().iter().find(|t| t.0.starts_with("rgba [")).unwrap().1.center();
        frame(click(rg), &mut cur, &mut combo);
        frame(vec![], &mut cur, &mut combo);
        assert_eq!(cur, RGBA);
    }
}

// GEAR_COMP_TEST_DISPLAY=file: did the tiles shown by the viewer stay the ones
// computed? (read back at the start of the next frame, after display); automatic zooms on
// the viewed node, then exit.
thread_local! {
    static DISPLAY: std::cell::RefCell<(u32, Vec<adam_engine::TileRef>, Vec<u64>, Option<std::fs::File>)> = Default::default();
}

thread_local! {
    /// GEAR_COMP_TEST_TWEAK: viewer tiles of the frame and their sums when computed.
    static TWEAK_SEEN: std::cell::RefCell<Option<(Vec<adam_engine::TileRef>, Vec<u64>)>> = const { std::cell::RefCell::new(None) };
}

/// Windows draws egui's `Grab` as a four-arrow cross: the panels' tabs (egui_dock) ask for it
/// as soon as they are hovered. A tab is clicked far more than dragged: the plain arrow there
/// (Gear Comp's own handles ask for the hand).
fn no_grab_cursor(ctx: &egui::Context) {
    if ctx.output(|o| o.cursor_icon) == egui::CursorIcon::Grab {
        ctx.set_cursor_icon(egui::CursorIcon::Default);
    }
}

fn words_sum(w: &[u32]) -> u64 {
    w.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ *v as u64).wrapping_mul(0x100_0000_01b3))
}

fn display_check(engine: &mut Engine, ctx: &egui::Context) {
    let Some(path) = std::env::var_os("GEAR_COMP_TEST_DISPLAY") else { return };
    use std::io::Write as _;
    DISPLAY.with(|d| {
        let mut d = d.borrow_mut();
        if d.3.is_none() {
            d.3 = std::fs::File::create(&path).ok();
        }
        let shot = ctx.input(|i| {
            i.raw.events.iter().find_map(|e| match e {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        });
        if let Some(img) = shot {
            // screen center: difference between neighboring rows / neighboring columns, saturated pixels
            let (w, h) = (img.size[0], img.size[1]);
            let px = |x: usize, y: usize| img.pixels[y * w + x].to_array();
            let (mut dy, mut dx, mut sat, mut n) = (0f64, 0f64, 0usize, 0usize);
            for y in (h / 4..3 * h / 4).step_by(2) {
                for x in (w / 4..3 * w / 4).step_by(2) {
                    let (a, b, c) = (px(x, y), px(x, y + 1), px(x + 1, y));
                    for k in 0..3 {
                        dy += (a[k] as f64 - b[k] as f64).abs();
                        dx += (a[k] as f64 - c[k] as f64).abs();
                    }
                    let (mx, mn) = (a[0].max(a[1]).max(a[2]) as f64, a[0].min(a[1]).min(a[2]) as f64);
                    sat += ((mx - mn) / mx.max(1.0) > 0.6) as usize;
                    n += 1;
                }
            }
            let k = d.0;
            // striped capture: saved for analysis (GEAR_COMP_TEST_SAVE = folder)
            if dy / dx.max(1e-9) > 2.5 {
                if let Some(dir) = std::env::var_os("GEAR_COMP_TEST_SAVE") {
                    let bytes: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
                    if let Ok(f) = std::fs::File::create(std::path::Path::new(&dir).join(format!("raye_{k}.png"))) {
                        let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w as u32, h as u32);
                        enc.set_color(png::ColorType::Rgba);
                        enc.set_depth(png::BitDepth::Eight);
                        if let Ok(mut wr) = enc.write_header() {
                            let _ = wr.write_image_data(&bytes);
                        }
                    }
                }
            }
            if let Some(f) = d.3.as_mut() {
                let _ = writeln!(f, "capture {k}: rows/columns {:.2}, saturated pixels {:.1} %", dy / dx.max(1e-9), sat as f64 * 100.0 / n.max(1) as f64);
            }
        }
        if d.1.is_empty() || std::env::var_os("GEAR_COMP_TEST_READBACK").is_none() {
            d.1.clear();
            return;
        }
        let slots = std::mem::take(&mut d.1);
        let sums = std::mem::take(&mut d.2);
        let now: Vec<u64> = engine.read_tiles_half(&slots).iter().map(|w| words_sum(w)).collect();
        let changed = now.iter().zip(&sums).filter(|(a, b)| a != b).count();
        let words = engine.read_tiles_half(&slots);
        let t = adam_core::TILE as usize;
        let (mut dy, mut dx, mut wild) = (0f64, 0f64, 0usize);
        let g = |w: &Vec<u32>, x: usize, y: usize| half::f16::from_bits((w[(y * t + x) * 2] >> 16) as u16).to_f32() as f64;
        for w in &words {
            if w.len() < t * t * 2 {
                continue;
            }
            for y in (0..t - 1).step_by(4) {
                for x in (0..t - 1).step_by(4) {
                    let v = g(w, x, y);
                    wild += (!v.is_finite() || v.abs() > 100.0) as usize;
                    let (a, b) = ((g(w, x, y + 1) - v).abs(), (g(w, x + 1, y) - v).abs());
                    if a.is_finite() && b.is_finite() {
                        dy += a;
                        dx += b;
                    }
                }
            }
        }
        let stripes = dy / dx.max(1e-9);
        let k = d.0;
        if let Some(f) = d.3.as_mut() {
            let _ = writeln!(f, "frame {k}: {} tiles shown, changed between the computation and the next frame: {changed}, rows/columns {stripes:.2}, wild values {wild}", slots.len());
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn display_drive(app: &mut App, slots: &[adam_engine::TileRef], level: u32, levels: u32, img_w: u32, img_h: u32, vp_w: f32, vp_h: f32, ctx: &egui::Context) {
    if std::env::var_os("GEAR_COMP_TEST_DISPLAY").is_none() {
        return;
    }
    let sums: Vec<u64> = if std::env::var_os("GEAR_COMP_TEST_READBACK").is_some() { app.engine.read_tiles_half(slots).iter().map(|w| words_sum(w)).collect() } else { Vec::new() };
    let k = DISPLAY.with(|d| {
        let mut d = d.borrow_mut();
        d.1 = slots.to_vec();
        d.2 = sums;
        d.0 += 1;
        d.0
    });
    // viewed node (GEAR_COMP_TEST_VIEW); continuous fast zoom like with the wheel: full frame →
    // 100 % → full frame in 40 frames, 6 times
    if let Some(name) = std::env::var_os("GEAR_COMP_TEST_VIEW") {
        let name = name.to_string_lossy().to_string();
        let v = app.engine.graph.ids().find(|&i| app.engine.graph.get(i).is_some_and(|n| n.name == name));
        if v.is_some() && app.graph_ui.viewed != v {
            app.engine.graph.set_viewed(v);
            app.graph_ui.viewed = v;
        }
    }
    // 60-frame cycles: zoom up to 400 % (20 frames), pan in the image (20),
    // zoom out to full frame (20); a different spot each cycle
    if k >= 30 + 8 * 60 {
        DISPLAY.with(|d| d.borrow_mut().3.take());
        std::process::exit(0);
    }
    if k % 4 == 0 {
        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
    }
    const SPOTS: [(f32, f32); 9] = [(0.5, 0.5), (0.3, 0.4), (0.7, 0.6), (0.2, 0.7), (0.8, 0.3), (0.45, 0.25), (0.6, 0.8), (0.35, 0.55), (0.65, 0.45)];
    let fit = (img_w as f32 / vp_w).max(img_h as f32 / vp_h).max(1.0);
    let (scale, cx, cy) = if k < 30 {
        (fit, 0.5, 0.5)
    } else {
        let c = ((k - 30) / 60) as usize;
        let f = (k - 30) % 60;
        let (a, b) = (SPOTS[c % 9], SPOTS[(c + 1) % 9]);
        let lerp = |t: f32| (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
        if f < 20 {
            (fit * (0.25 / fit).powf(f as f32 / 19.0), a.0, a.1)
        } else if f < 40 {
            let p = lerp((f - 20) as f32 / 19.0);
            (0.25, p.0, p.1)
        } else {
            (0.25 * (fit / 0.25).powf((f - 40) as f32 / 19.0), b.0, b.1)
        }
    };
    app.scale = scale;
    app.view_x = img_w as f32 * cx - vp_w * app.scale * 0.5;
    app.view_y = img_h as f32 * cy - vp_h * app.scale * 0.5;
    let _ = (level, levels);
    ctx.request_repaint();
}

// GEAR_COMP_DIAG=file: diagnostic log during normal work. On each frame: viewed
// node, zoom, level, and the state of the displayed tiles (read back: crazy values, stripes in
// the data); plus graphics card errors.
fn diag_line(text: &str) {
    use std::io::Write as _;
    static FILE: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let f = FILE.get_or_init(|| std::env::var_os("GEAR_COMP_DIAG").and_then(|p| std::fs::File::create(p).ok()).map(std::sync::Mutex::new));
    if let Some(m) = f {
        let t = T0.get_or_init(Instant::now).elapsed().as_secs_f64();
        if let Ok(mut fh) = m.lock() {
            let _ = writeln!(fh, "{t:9.2} s  {text}");
            let _ = fh.flush();
        }
    }
}

fn diag_frame(app: &mut App, slots: &[adam_engine::TileRef], level: u32) {
    if std::env::var_os("GEAR_COMP_DIAG").is_none() || slots.is_empty() {
        return;
    }
    let name = app.graph_ui.viewed.and_then(|v| app.engine.graph.get(v)).map(|n| n.name.clone()).unwrap_or_default();
    let words = app.engine.read_tiles_half(slots);
    let t = adam_core::TILE as usize;
    let (mut dy, mut dx, mut wild, mut empty) = (0f64, 0f64, 0usize, 0usize);
    // white tiles: most samples at 1 or more on r, g and b
    let mut white = Vec::new();
    let g = |w: &Vec<u32>, x: usize, y: usize, c: usize| {
        let v = w[(y * t + x) * 2 + c / 2];
        half::f16::from_bits(if c % 2 == 0 { v as u16 } else { (v >> 16) as u16 }).to_f32() as f64
    };
    for (wi, w) in words.iter().enumerate() {
        if w.len() < t * t * 2 {
            empty += 1;
            continue;
        }
        let (mut n, mut hi) = (0, 0);
        for y in (0..t).step_by(8) {
            for x in (0..t).step_by(8) {
                n += 1;
                if (0..3).all(|c| { let v = g(w, x, y, c); !v.is_finite() || v >= 0.98 }) {
                    hi += 1;
                }
            }
        }
        if hi * 10 >= n * 9 {
            white.push(wi);
        }
        for y in (0..t - 1).step_by(4) {
            for x in (0..t - 1).step_by(4) {
                for c in 0..3 {
                    let v = g(w, x, y, c);
                    if !v.is_finite() || v.abs() > 100.0 {
                        wild += 1;
                        continue;
                    }
                    let (a, b) = ((g(w, x, y + 1, c) - v).abs(), (g(w, x + 1, y, c) - v).abs());
                    if a.is_finite() && b.is_finite() {
                        dy += a;
                        dx += b;
                    }
                }
            }
        }
    }
    let st = app.engine.stats;
    diag_line(&format!(
        "{name} | zoom {:.0} % level {level} | {} tiles, {empty} without data | wild values {wild} | rows/columns {:.2} | out of memory {} | pool {}/{}",
        100.0 / app.scale,
        slots.len(),
        dy / dx.max(1e-9),
        st.out_of_memory,
        app.engine.used_slots(),
        app.engine.slots
    ));
    if !white.is_empty() || app.engine.last_fit.is_some() {
        diag_line(&format!("   white tiles {} (of {}), in bands: {:?} (bands, tiles left missing, overflows of the last pass)", white.len(), slots.len(), app.engine.last_fit));
    }
}

#[cfg(test)]
mod save_scene_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn legacy_save_in_place_and_save_as() {
        use adam_engine::Graph;
        let dir = std::env::temp_dir().join(format!("adam_legacy_save_{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let file = dir.join("shot.adam");
        Graph::default().save(&file).unwrap();
        let open = scene_to_open(&json!({"path": file}), None).unwrap();
        let mut graph = Graph::load(&open).unwrap();
        graph.add("Blur1", adam_engine::NodeKind::Blur, vec![None], [0.0, 0.0]);
        win_save(&json!({}), Some(&open), |p| graph.save(&p).map_err(|e| e.to_string())).unwrap();
        assert_eq!(Graph::load(&file).unwrap().ids().count(), 1);
        assert!(!dir.join("shot.gcomp").exists());

        graph.add("Blur2", adam_engine::NodeKind::Blur, vec![None], [0.0, 0.0]);
        let args = json!({"mode": "save_as", "path": "shot"});
        let receipt = win_save(&args, Some(&open), |p| graph.save(&p).map_err(|e| e.to_string())).unwrap();
        let copy = dir.join("shot.gcomp");
        assert_eq!(receipt["path"], json!(copy));
        assert_eq!(Graph::load(&copy).unwrap().ids().count(), 2);
        assert_eq!(Graph::load(&file).unwrap().ids().count(), 1);
        assert_eq!(scene_to_open(&json!({"path": "shot"}), Some(&open)).unwrap(), copy);
        assert_eq!(list_scenes(&json!({}), Some(&open), &[])["scenes"].as_array().unwrap().len(), 2);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn report_the_written_path_and_refuse_invalid_destinations() {
        let dir = std::env::temp_dir().join(format!("adam_save_tool_{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let file = dir.join("shot_v001.adam");
        let copy = dir.join("copy.gcomp");
        assert!(win_save(&json!({"mode":"save_as","path":"copy.adam"}), Some(&file), |_| unreachable!()).unwrap_err().contains("copy.gcomp"));
        let receipt = win_save(&json!({"mode":"save_as","path":"copy.gcomp"}), Some(&file), |path| {
            assert_eq!(path, copy);
            std::fs::write(path, "saved").map_err(|e| e.to_string())
        }).unwrap();
        assert_eq!(receipt, json!({"ok":true,"path":copy}));
        assert_eq!(std::fs::read_to_string(&copy).unwrap(), "saved");
        assert_eq!(win_save(&json!({}), Some(&file), |_| Err("write failed".into())).unwrap_err(), "write failed");
        assert!(win_save(&json!({}), None, |_| unreachable!()).is_err());
        assert!(win_save(&json!({"path":"x.txt"}), Some(&file), |_| unreachable!()).is_err());
        assert!(win_save(&json!({"path":"."}), Some(&file), |_| unreachable!()).is_err());
        let dest = dir.join("untitled.gcomp");
        let save = json!({"mode":"save_as", "path":dir.join("untitled")});
        assert_eq!(win_save(&save, None, |_| Ok(())).unwrap()["path"], json!(dest));
        let next = adam_engine::paths::next_version(&file);
        let v = json!({"mode":"new_version"});
        let receipt = win_save(&v, Some(&file), |path| std::fs::write(path, "v2").map_err(|e| e.to_string())).unwrap();
        assert_eq!(receipt["path"], json!(next));
        assert!(win_save(&v, Some(&file), |_| unreachable!()).is_err());
        // a version saved under an older ending counts as well
        let old = next.with_extension("adam");
        std::fs::rename(next, &old).unwrap();
        assert!(win_save(&v, Some(&file), |_| unreachable!()).unwrap_err().contains("shot_v002.adam"));
        std::fs::remove_file(old).unwrap();
        std::fs::remove_file(copy).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn invalid_arguments_never_mean_overwrite_the_open_scene() {
        let path = PathBuf::from("a.adam");
        for bad in [
            json!(null), json!([]), json!("save"), json!({"paht":"other.adam"}), json!({"path":42}), json!({"path":null}), json!({"path":"  "}),
            json!({"mode":false}), json!({"mode":null}), json!({"mode":"other"}), json!({"mode":"save_as"}),
        ] {
            assert!(win_save(&bad, Some(&path), |_| panic!("unexpected write for {bad}")).is_err());
        }
        let batch = json!({"calls":[{"tool":"save_scene","args":null}]});
        let info = adam_engine::agent_robust::batch(&batch, |_, a| win_save(a, Some(&path), |_| unreachable!())).unwrap();
        assert_eq!(info["failed"], 1);
        let receipt = win_save(&json!({}), Some(&path), |_| Ok(())).unwrap();
        assert_eq!(receipt, json!({"ok":true,"path":path}));
    }

    #[test]
    fn a_failed_write_reaches_the_batch_before_the_next_call() {
        let path = PathBuf::from("a.adam");
        for stop in [true, false] {
            let args = json!({"calls":[{"tool":"save_scene"},{"tool":"edit"}],"stop_on_error":stop});
            let mut edited = false;
            let info = adam_engine::agent_robust::batch(&args, |name, a| {
                if name == "save_scene" {
                    return win_save(a, Some(&path), |_| Err("write failed".into()));
                }
                edited = true;
                Ok(json!({}))
            }).unwrap();
            assert_eq!(edited, !stop);
            assert_eq!(info["results"][0]["error"], "write failed");
        }
    }
}

#[cfg(test)]
mod open_scene_tests {
    use super::*;

    /// The assistant opens a scene by full path or by name next to the current one; anything
    /// else is refused; the folder lists its scenes.
    #[test]
    fn ouvrir_une_scene() {
        let d = std::env::temp_dir().join(format!("adam_open_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("a.adam"), "x").unwrap();
        std::fs::write(d.join("notes.txt"), "x").unwrap();
        let cur = d.join("cur.adam");
        assert_eq!(scene_to_open(&serde_json::json!({"path": "a"}), Some(&cur)).unwrap(), d.join("a.adam"));
        assert!(scene_to_open(&serde_json::json!({"path": d.join("a.adam")}), None).is_ok());
        assert!(scene_to_open(&serde_json::json!({"path": "notes.txt"}), Some(&cur)).is_err());
        assert!(scene_to_open(&serde_json::json!({"path": "absent"}), Some(&cur)).is_err());
        let l = list_scenes(&serde_json::json!({}), Some(&cur), &[]);
        assert_eq!(l["scenes"], serde_json::json!(["a.adam"]));
        let image = d.join("a.exr");
        let old = d.join("a.exr.adam.ron");
        assert_eq!(graph_path_for(&image), d.join("a.exr.gcomp"));
        std::fs::write(&old, "x").unwrap();
        assert_eq!(graph_path_for(&image), old);
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[derive(Default)]
struct ToolActions {
    play_req: Option<i8>,
    select_req: Option<Vec<usize>>,
    script_req: Vec<(String, bool)>,
    reverted: bool,
    win_req: Vec<WinReq>,
}

/// A File / Edit / Render menu action asked by an agent (`assistant_run`): applied after the tools.
enum WinReq {
    New,
    Undo(usize),
    Redo(usize),
    /// A Write in the window, or in the background (None: every Write); the last flag: asked by
    /// an agent (not a Python script), checked again just before it starts (`start_agent_render`).
    Render(Option<usize>, bool, bool),
    Cancel(u64),
    /// History of a particular tab and scene session. Restore the prior tab afterwards.
    InScene((u32, u64), Box<WinReq>),
    /// The scenes' tabs (`scene_tabs` tool): show one, a new empty one, close one (its tab's
    /// number; the save question when it has changes).
    Switch(u32),
    NewTab,
    CloseTab(u32),
}


/// The `save_scene` tool, checked before the window saves: an untitled scene needs a path, a
/// path is a scene file in a folder that exists, a new version never replaces a file.
fn win_save(a: &serde_json::Value, current: Option<&std::path::Path>, write: impl FnOnce(PathBuf) -> Result<(), String>) -> Result<serde_json::Value, String> {
    // A malformed destination must never turn a Save As into a plain Save.
    let a = a.as_object().ok_or("save_scene expects an object")?;
    if let Some(key) = a.keys().find(|k| !matches!(k.as_str(), "path" | "mode" | "scene")) {
        return Err(format!("unknown save_scene argument “{key}”"));
    }
    let given = a.get("path").map(|v| v.as_str().map(str::trim).filter(|s| !s.is_empty()).ok_or("expected a non-empty “path”")).transpose()?;
    let mode = a.get("mode").map(|v| v.as_str().ok_or("expected a save mode")).transpose()?.unwrap_or("save");
    let checked = |p: &str| -> Result<PathBuf, String> {
        if Path::new(p).file_name().is_none() || p.ends_with(['/', '\\']) {
            return Err(format!("{p} is not a Gear Comp scene (.gcomp)"));
        }
        let mut p = PathBuf::from(p);
        if p.is_relative() {
            if let Some(dir) = current.and_then(|c| c.parent()) {
                p = dir.join(p);
            }
        }
        let p = adam_core::scene::with_default_extension(p);
        if !adam_core::scene::is_scene(&p) {
            return Err(format!("{} is not a Gear Comp scene (.gcomp)", p.display()));
        }
        if !p.parent().is_some_and(|d| d.as_os_str().is_empty() || d.is_dir()) {
            return Err(format!("the folder of {} does not exist", p.display()));
        }
        let new = adam_core::scene::renewed(&p);
        if new != p && !p.is_file() && current != Some(p.as_path()) {
            return Err(format!("a new scene is saved as {}", new.display()));
        }
        Ok(p)
    };
    let path: Result<PathBuf, String> = match mode {
        "save" => match (given, current) {
            (Some(p), _) => checked(p),
            (None, Some(c)) => Ok(c.to_path_buf()),
            (None, None) => Err("the scene was never saved: give “path” (.gcomp by default)".into()),
        },
        "save_as" => checked(given.ok_or("missing argument “path” (.gcomp by default)")?),
        "new_version" => {
            let Some(c) = current else { return Err("the scene was never saved: use save with a “path” first".into()) };
            let next = adam_engine::paths::next_version(c);
            if let Some(there) = adam_core::scene::taken(&next) {
                return Err(format!("{} already exists: not overwritten", there.display()));
            }
            Ok(next)
        }
        other => Err(format!("unknown mode “{other}” (save, save_as, new_version)")),
    };
    let path = path?;
    write(path.clone())?;
    Ok(serde_json::json!({"ok": true, "path": path}))
}
