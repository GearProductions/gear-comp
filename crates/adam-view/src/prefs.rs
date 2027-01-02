//! Gear Comp's preferences: memory, caches, playback, recent scenes. File
//! `%APPDATA%\GearComp\preferences.ron`; an environment variable (`GEAR_COMP_RAM_CACHE_GB`…)
//! takes precedence over the setting (tests).

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Serialize, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct Prefs {
    /// RAM reserved for decoded sequence frames (GB).
    pub ram_cache_gb: u32,
    /// Local copy of sequences: folder and maximum size (GB).
    pub seq_cache_dir: String,
    pub seq_cache_gb: u32,
    /// Disk cache of decoded layers (LZ4): folder and maximum size (GB).
    pub disk_cache_dir: String,
    pub disk_cache_gb: u32,
    /// Folder of the DiskCache nodes' frames and its maximum size (GB).
    pub node_cache_dir: String,
    pub node_cache_gb: u32,
    /// Graphics card memory for tiles (MB).
    pub vram_mb: u32,
    /// Compute and draw on the processor (lavapipe) instead of the graphics card, from the next
    /// start (`GEAR_COMP_GPU=cpu`): for machines without a usable card.
    pub use_cpu: bool,
    /// Frame rate of new scenes (frames / s).
    pub default_fps: f32,
    /// Recently opened scenes (most recent first).
    pub recent: Vec<String>,
    /// Technical info lines at the bottom of the window (graphics card, OCIO, messages).
    pub show_status: bool,
    /// Interface language: "en" (default) or "fr".
    pub language: String,
    /// Once per launch, the list of releases is read to tell of a newer version. Off: no
    /// request is made.
    pub check_updates: bool,
    /// Viewer inputs (1 to 4): 0 in the viewer bar, 1 above the Node Graph, 2 both.
    pub viewer_inputs_at: u8,
    /// Node Graph appearance (wires, nodes, text, colors).
    pub graph: GraphStyle,
    /// Viewer info bar (bottom right): pixel position and values.
    pub viewer_info: bool,
    /// The 2D viewer's tools: matte overlay, skip, pixel aspect (viewer2d.rs).
    pub viewer2d: crate::viewer2d::ViewerOpts,
    /// Info bar values: 0 decimals, 1 out of 255 (8 bits), 2 stops (log2).
    pub viewer_info_mode: u8,
    /// Viewer proxy (1/2, 1/4, 1/8 in the viewer bar, Ctrl+P) offered or not.
    pub proxy_enabled: bool,
    /// When paused, the cache fills in the background with the whole clip (stopped as soon as anything
    /// is touched, resumed after one second without action).
    pub fill_cache_paused: bool,
    /// Playback resolution of sequences and clips: −1 automatic (½, then ¼, ⅛ if the
    /// frame rate can't keep up), 0 full, 1 ½, 2 ¼, 3 ⅛. When stopped: always full resolution.
    pub play_level: i32,
    /// Viewer composition guide (viewer bar menu, geo_ui::GUIDE_CHOICES; 0 = none),
    /// number of grid cells, orientation of the spiral / triangles (quarter turn).
    pub view_guide: u32,
    pub view_guide_grid: u32,
    pub view_guide_orient: u8,
    /// Viewer aspect mask (geo_ui::MASK_CHOICES; 0 = none) and how dark it shades (0..1).
    pub view_mask: u32,
    pub view_mask_dark: f32,
    /// Node creation shortcuts: node name (catalog) → key ("G", "Shift+B"…).
    pub node_keys: std::collections::BTreeMap<String, String>,
    /// Default creation shortcuts already offered (1: M = Merge, 2: Shift+A = AddMix): added only
    /// once to existing preferences, then free to be removed.
    pub node_keys_v: u32,
    /// The user's own keys for the shortcuts of `shortcuts::ACTIONS`: action id → key
    /// ("frame_nodes" → "Shift+G"); an action not listed keeps its default keys.
    pub shortcut_keys: std::collections::BTreeMap<String, String>,
    /// Version of `shortcut_keys` (1: the first table). 0 in files written before it: the
    /// defaults, nothing to convert.
    #[serde(default)]
    pub shortcut_keys_v: u32,
    /// The old defaults replaced by the current ones (1: RAM and card memory, snapping, timeline
    /// height, graph appearance), once. 0 in files written before it.
    #[serde(default)]
    pub defaults_v: u32,
    /// Favorite nodes (catalog names): at the top of the Tab list, the right-click list and the Node menu.
    pub node_favorites: Vec<String>,
    /// Share table of scene paths: `from=to` entries, one per line (or `;`), each opening the
    /// side that does not exist on this system as the side that does (`adam_engine::paths`;
    /// after `GEAR_COMP_PATH_MAP`). Empty: the build's default (`paths::DEFAULT_MAP`).
    pub path_map: String,
    /// Network machines a scene path may reach besides those of the share table (names or
    /// addresses, one per line; `adam_engine::paths::trusted_hosts`).
    pub trusted_hosts: String,
    /// The render queue folder last sent to (Render > Send to farm…).
    pub farm_queue: String,
    /// The timeline card was added to the saved layout (Gear step 5), once.
    pub timeline_card: bool,
    /// The timeline's marks and frame fields: 0 frames, 1 seconds, 2 timecode.
    pub tl_units: u8,
    /// The timeline card's height in points (40: the board's; the gap above it stretches it).
    pub timeline_h: f32,
    /// The window in full screen (F11), given back at start.
    pub fullscreen: bool,
    /// The broadcast monitor's screen (Ctrl+U): 0 the first screen other than Gear Comp's, k the
    /// k-th screen.
    pub broadcast_screen: u32,
    /// A scene opened or created while the current one has a file or changes goes into a new tab
    /// (scene_tabs.rs); off: it replaces the current scene, after the save question.
    pub open_in_tab: bool,
    /// Interface look: theme, accent, tint, contrast, radii, density, text size.
    pub ui: crate::gear_theme::UiPrefs,
    /// The viewer's 3D view: grid, lens, clipping, background, display, soft selection.
    pub view3d: crate::view3d_tools::View3dSettings,
}

/// Node Graph appearance, adjustable in the preferences.
#[derive(Serialize, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct GraphStyle {
    pub background: [u8; 3],
    pub wire_width: f32,
    pub wire_color: [u8; 3],
    pub wire_selected: [u8; 3],
    pub arrow_size: f32,
    /// Node corner rounding (0: plain rectangle).
    pub node_round: f32,
    pub border_width: f32,
    pub border_color: [u8; 3],
    pub selected_color: [u8; 3],
    pub text_size: f32,
    pub text_color: [u8; 3],
    /// Size of the connection points (1 = normal).
    pub pin_scale: f32,
    /// Grid snapping while moving nodes: snap distance (screen
    /// pixels), 0: no snapping.
    pub snap_strength: f32,
    /// Overview at the bottom right, when nodes go off screen.
    pub overview: bool,
    /// Wire dragged near the edge: width of the scrolling zone (pixels), speed (pixels
    /// per second at the edge), distance to travel from the start before it activates.
    pub autopan_edge: f32,
    pub autopan_speed: f32,
    pub autopan_arm: f32,
    /// A double-click on a node shows it in the viewer's active input (on), or only selects and
    /// frames it, like F (off: the viewer's inputs then change only with 1 to 4).
    pub double_click_views: bool,
    /// Expression links drawn as green arrows between the nodes (Alt+E).
    pub expr_links: bool,
}

impl Default for GraphStyle {
    fn default() -> Self {
        GraphStyle {
            background: [30, 30, 30],
            wire_width: 1.6,
            wire_color: [170, 170, 170],
            wire_selected: [255, 200, 60],
            arrow_size: 11.0,
            node_round: 3.5,
            border_width: 2.2,
            border_color: [90, 90, 90],
            selected_color: [255, 200, 60],
            text_size: 13.0,
            text_color: [255, 255, 255],
            pin_scale: 0.8,
            snap_strength: 5.0,
            overview: true,
            autopan_edge: 60.0,
            autopan_speed: 900.0,
            autopan_arm: 30.0,
            double_click_views: true,
            expr_links: true,
        }
    }
}

impl Default for Prefs {
    fn default() -> Self {
        Prefs {
            ram_cache_gb: default_ram_gb(),
            seq_cache_dir: adam_core::platform::cache_root().join("seq").to_string_lossy().replace('\\', "/"),
            seq_cache_gb: 80,
            disk_cache_dir: adam_core::platform::cache_root().to_string_lossy().replace('\\', "/"),
            disk_cache_gb: 30,
            node_cache_dir: adam_engine::node_cache::default_dir().to_string_lossy().replace('\\', "/"),
            node_cache_gb: adam_engine::node_cache::DEFAULT_GB as u32,
            vram_mb: default_vram_mb(),
            use_cpu: false,
            default_fps: 25.0,
            recent: Vec::new(),
            show_status: false,
            language: "en".into(),
            check_updates: true,
            viewer_inputs_at: 0,
            graph: GraphStyle::default(),
            viewer_info: true,
            viewer2d: Default::default(),
            viewer_info_mode: 0,
            proxy_enabled: true,
            fill_cache_paused: true,
            play_level: -1,
            view_guide: 0,
            view_guide_grid: 6,
            view_guide_orient: 0,
            view_mask: 0,
            view_mask_dark: 0.75,
            node_keys: [("Grade".to_string(), "G".to_string()), ("Merge".to_string(), "M".to_string()), ("AddMix".to_string(), "Shift+A".to_string())].into_iter().collect(),
            node_keys_v: 2,
            shortcut_keys: Default::default(),
            shortcut_keys_v: 1,
            defaults_v: 1,
            node_favorites: Vec::new(),
            path_map: String::new(),
            trusted_hosts: String::new(),
            farm_queue: String::new(),
            timeline_card: false,
            tl_units: 0,
            timeline_h: 40.0,
            fullscreen: false,
            broadcast_screen: 0,
            open_in_tab: true,
            ui: crate::gear_theme::UiPrefs::default(),
            view3d: Default::default(),
        }
    }
}

/// The preferences at `p`; a file there that cannot be read (cut short, a value of another
/// version) is renamed `preferences.bad.ron` before the defaults are taken. It was read as
/// nothing, and the next save wrote the defaults over it: shortcuts, cache folders, graph style
/// gone for good.
///
/// Only a file that is not there means "no preferences yet". One that is there and cannot be
/// read now (held by another program for a moment, a folder that does not answer) is left as it
/// is, and nothing is saved over it in this session (`Trouble::NotRead`); so is one that could
/// not be moved aside.
fn read_or_set_aside(p: &std::path::Path) -> (Prefs, Option<Trouble>) {
    read_ron_or_set_aside(p)
}

/// Any settings file written as RON (the preferences, the saved workspaces), read the same way:
/// one that cannot be read is renamed `<name>.bad.ron` before the defaults are taken
/// (`Trouble::SetAside`); one that is there and cannot be read now, or cannot be moved aside, is
/// left as it is (`Trouble::NotRead`), and the caller saves nothing over it in this session.
pub(crate) fn read_ron_or_set_aside<T: serde::de::DeserializeOwned + Default>(p: &std::path::Path) -> (T, Option<Trouble>) {
    let bytes = match std::fs::read(p) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (T::default(), None),
        Err(e) => return (T::default(), Some(Trouble::NotRead(e.to_string()))),
    };
    let why = match std::str::from_utf8(&bytes).map_err(|e| e.to_string()).and_then(|t| ron::from_str::<T>(t).map_err(|e| e.to_string())) {
        Ok(v) => return (v, None),
        Err(e) => e,
    };
    let bad = p.with_extension("bad.ron");
    match std::fs::rename(p, &bad) {
        Ok(()) => (T::default(), Some(Trouble::SetAside(bad))),
        Err(_) => (T::default(), Some(Trouble::NotRead(why))),
    }
}

/// Why the settings are the defaults although a file was there.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Trouble {
    /// Damaged (cut short, a value of another version): moved to this path.
    SetAside(PathBuf),
    /// Could not be read, or could not be moved aside (the reason): left where it is, and
    /// `Prefs::save` writes nothing in this session.
    NotRead(String),
}

/// The first trouble met reading the preferences in this session, until the window has said it.
static TROUBLE: std::sync::Mutex<Option<Trouble>> = std::sync::Mutex::new(None);
/// Set once the file was left unread: saving would write the defaults over it.
static SAVE_HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The line the window shows once at startup when the preferences could not be read (None
/// otherwise, and after the first call): where the copy is, or that nothing will be saved.
pub fn startup_notice() -> Option<String> {
    let trouble = TROUBLE.lock().ok()?.take()?;
    Some(notice_text(&trouble))
}

fn notice_text(trouble: &Trouble) -> String {
    use crate::i18n::{fill, t};
    match trouble {
        Trouble::SetAside(bad) => fill(t("Preferences could not be read: kept as {}, defaults used"), &[&bad.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()]),
        Trouble::NotRead(why) => fill(t("Preferences could not be read ({}): defaults used, nothing is saved over them in this session"), &[why]),
    }
}

/// The file `write_atomic` writes before renaming it over `p`: one per process (two windows
/// saving at once shared one, and a rename could carry the other's half-written file).
fn temp_path(p: &std::path::Path) -> PathBuf {
    let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    p.with_file_name(format!("{name}.tmp-{}", std::process::id()))
}

/// Writes a settings file whole or not at all: beside it, then renamed over it (written in place,
/// a crash or a full disk during the write left it cut short, and it was then read as empty).
/// Its folder is made when missing.
pub fn write_atomic(p: &std::path::Path, bytes: impl AsRef<[u8]>) -> std::io::Result<()> {
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = temp_path(p);
    let done = std::fs::write(&tmp, bytes).and_then(|()| adam_core::platform::rename_replacing(&tmp, p));
    if done.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    done
}

fn path() -> Option<PathBuf> {
    Some(adam_core::platform::config_dir().join("preferences.ron"))
}

/// A settings file written as JSON (`assistant.json`), read like the preferences:
/// one that is there and does not read (cut short, a value of another version) is renamed
/// `<name>.bad.json` before the defaults are taken. It was read as the defaults, and the next
/// change of a setting wrote them over it: the assistant's key, the AI server's folders gone for good.
///
/// The second value is true when the file is there but could not be read (or not moved aside): it is
/// left as it is, and the caller saves nothing over it in this session.
pub fn read_json_or_set_aside<T: serde::de::DeserializeOwned + Default>(p: &std::path::Path) -> (T, bool) {
    let bytes = match std::fs::read(p) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (T::default(), false),
        Err(e) => {
            note!("{} could not be read ({e}): defaults used, nothing saved over it", p.display());
            return (T::default(), true);
        }
    };
    let why = match serde_json::from_slice::<T>(&bytes) {
        Ok(v) => return (v, false),
        Err(e) => e,
    };
    let bad = p.with_extension("bad.json");
    match std::fs::rename(p, &bad) {
        Ok(()) => {
            note!("{} could not be read ({why}): kept as {}, defaults used", p.display(), bad.display());
            (T::default(), false)
        }
        Err(e) => {
            note!("{} could not be read ({why}) nor kept aside ({e}): defaults used, nothing saved over it", p.display());
            (T::default(), true)
        }
    }
}

impl Prefs {
    pub fn load() -> Prefs {
        let (p, trouble) = path().map(|p| read_or_set_aside(&p)).unwrap_or_default();
        if let Some(trouble) = trouble {
            if matches!(trouble, Trouble::NotRead(_)) {
                SAVE_HELD.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            if let Ok(mut first) = TROUBLE.lock() {
                first.get_or_insert(trouble);
            }
        }
        Prefs::migrated(p)
    }

    /// Preferences read from a file brought up to date: shortcuts added since, old defaults
    /// replaced by the current ones.
    fn migrated(mut p: Prefs) -> Prefs {
        // M = Merge (14/10/2026), unless M is already used or Merge already has its shortcut
        if p.node_keys_v < 1 {
            if !p.node_keys.contains_key("Merge") && !p.node_keys.values().any(|k| k == "M") {
                p.node_keys.insert("Merge".into(), "M".into());
            }
            p.node_keys_v = 1;
        }
        // shortcut keys of before the table (none could be changed): nothing to convert
        if p.shortcut_keys_v < 1 {
            p.shortcut_keys_v = 1;
        }
        // Shift+A = AddMix (10/12/2026), unless Shift+A is already used or AddMix has its shortcut
        if p.node_keys_v < 2 {
            if !p.node_keys.contains_key("AddMix") && !p.node_keys.values().any(|k| k == "Shift+A") {
                p.node_keys.insert("AddMix".into(), "Shift+A".into());
            }
            p.node_keys_v = 2;
        }
        // the old defaults replaced by the current ones, once: a value the user picks afterwards that
        // happens to equal one of them is theirs (it was reset at every start)
        if p.defaults_v < 1 {
            // a timeline height the window wrote by itself (builds of 16 to 20/11/2026): every card was
            // held to 160 points, so the timeline's 40 became 160 less half a gap (158, 155 or 152 by
            // density) and was saved as if dragged there
            if [4.0f32, 10.0, 16.0].iter().any(|gap| (p.timeline_h - (160.0 - gap * 0.5)).abs() < 0.01) {
                p.timeline_h = 40.0;
            }
            // 48 GB: the old fixed default, replaced by a share of the machine's RAM
            // 48 GB then 40 % of RAM: the old defaults, replaced by the current default
            if p.ram_cache_gb == 48 || p.ram_cache_gb == (total_ram_gb() * 2 / 5).max(8) {
                p.ram_cache_gb = default_ram_gb();
            }
            // 8000 / 14000 MB: the old fixed defaults, replaced by a share of the workstation's card
            if p.vram_mb == 8000 || p.vram_mb == 14000 {
                p.vram_mb = default_vram_mb();
            }
            // snapping: 12 and 4, the old defaults
            if p.graph.snap_strength == 12.0 || p.graph.snap_strength == 4.0 {
                p.graph.snap_strength = 5.0;
            }
            // graph appearance still on the old defaults: the new ones
            let g = &mut p.graph;
            if g.arrow_size == 9.0 && g.node_round == 4.0 && g.border_width == 1.0 && g.pin_scale == 1.0 {
                let d = GraphStyle::default();
                (g.arrow_size, g.node_round, g.border_width, g.pin_scale) = (d.arrow_size, d.node_round, d.border_width, d.pin_scale);
            }
            p.defaults_v = 1;
        }
        // never more than what the card can hold (a larger scene crashed on opening)
        p.vram_mb = p.vram_mb.min(max_vram_mb());
        p
    }

    pub fn save(&self) {
        let Some(p) = path() else { return };
        // the file was there and could not be read: these are the defaults, not the user's
        if SAVE_HELD.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        if let Ok(t) = ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default()) {
            let _ = write_atomic(&p, t);
        }
    }

    /// Before opening: the settings read at startup go through the environment, unless
    /// a variable is already set.
    pub fn export_env(&self) {
        let set = |k: &str, v: String| {
            if std::env::var_os(k).is_none() {
                std::env::set_var(k, v);
            }
        };
        set("GEAR_COMP_RAM_CACHE_GB", self.ram_cache_gb.to_string());
        set("GEAR_COMP_SEQ_CACHE", self.seq_cache_dir.clone());
        set("GEAR_COMP_SEQ_CACHE_GB", self.seq_cache_gb.to_string());
        set("GEAR_COMP_CACHE", self.disk_cache_dir.clone());
        set("GEAR_COMP_CACHE_GB", self.disk_cache_gb.to_string());
        set("GEAR_COMP_NODE_CACHE", self.node_cache_dir.clone());
        set("GEAR_COMP_NODE_CACHE_GB", self.node_cache_gb.to_string());
        set("GEAR_COMP_POOL_MB", self.vram_mb.to_string());
        if self.use_cpu {
            set("GEAR_COMP_GPU", adam_engine::soft_gpu::CPU_NAME.to_string());
        }
        adam_engine::paths::set_prefs_map(&self.path_map);
        adam_engine::paths::set_prefs_hosts(&self.trusted_hosts);
        adam_engine::paths::set_scene_files(&self.recent);
    }

    /// Applies right away what can be (the rest: at next launch).
    pub fn apply_live(&self) {
        adam_engine::seq::set_ram_budget_gb(self.ram_cache_gb as u64);
        adam_engine::seq::set_mirror(&self.seq_cache_dir, self.seq_cache_gb as u64);
        std::env::set_var("GEAR_COMP_CACHE", &self.disk_cache_dir);
        std::env::set_var("GEAR_COMP_CACHE_GB", self.disk_cache_gb.to_string());
        std::env::set_var("GEAR_COMP_NODE_CACHE", &self.node_cache_dir);
        std::env::set_var("GEAR_COMP_NODE_CACHE_GB", self.node_cache_gb.to_string());
        adam_engine::paths::set_prefs_map(&self.path_map);
        adam_engine::paths::set_prefs_hosts(&self.trusted_hosts);
        adam_engine::paths::set_scene_files(&self.recent);
        crate::shortcuts::install(&self.shortcut_keys);
    }

    pub fn push_recent(&mut self, p: &std::path::Path) {
        let s = p.to_string_lossy().replace('\\', "/");
        // the same scene (without case on Windows only)
        self.recent.retain(|r| !adam_engine::paths::same(r, &s));
        self.recent.insert(0, s);
        self.recent.truncate(12);
        adam_engine::paths::set_scene_files(&self.recent);
        self.save();
    }
}

/// Whether the two cache folders (sequence copies, decoded layers) can be written; nothing is
/// cached in one that cannot.
pub fn caches_writable(p: &Prefs) -> (bool, bool) {
    let ok = |d: &str| adam_core::platform::dir_writable(std::path::Path::new(d));
    (ok(&p.seq_cache_dir), ok(&p.disk_cache_dir))
}

/// The message shown once the window is up when a cache folder cannot be written; None when
/// both can.
pub fn cache_warning(p: &Prefs) -> Option<String> {
    let (seq, disk) = caches_writable(p);
    let bad: Vec<&str> = [(seq, &p.seq_cache_dir), (disk, &p.disk_cache_dir)].into_iter().filter(|(ok, _)| !ok).map(|(_, d)| d.as_str()).collect();
    let text = crate::i18n::t("Cache folder not writable, nothing is cached there: {} (see Settings)");
    (!bad.is_empty()).then(|| crate::i18n::fill(text, &[&bad.join(", ")]))
}

/// Graphics card memory (MB): the largest card of the machine (DXGI).
pub fn gpu_vram_mb() -> Option<u32> {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE};
        static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        *V.get_or_init(|| unsafe {
            let f: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
            let mut best = 0u64;
            let mut i = 0;
            while let Ok(a) = f.EnumAdapters1(i) {
                i += 1;
                let Ok(d) = a.GetDesc1() else { continue };
                if d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                    best = best.max(d.DedicatedVideoMemory as u64);
                }
            }
            (best > 0).then_some((best >> 20) as u32)
        })
    }
    #[cfg(target_os = "linux")]
    {
        static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        *V.get_or_init(linux_vram_mb)
    }
    // unified memory: Metal lets one process use about two thirds of it
    #[cfg(target_os = "macos")]
    {
        adam_core::platform::total_ram().map(|b| (b * 2 / 3 >> 20) as u32)
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    None
}

/// Linux: AMD and Intel cards give their memory in sysfs, NVIDIA's through nvidia-smi.
#[cfg(target_os = "linux")]
fn linux_vram_mb() -> Option<u32> {
    let mut best = 0u64;
    for d in std::fs::read_dir("/sys/class/drm").into_iter().flatten().flatten() {
        for f in ["device/mem_info_vram_total", "device/lmem_total_bytes"] {
            if let Some(b) = std::fs::read_to_string(d.path().join(f)).ok().and_then(|s| s.trim().parse::<u64>().ok()) {
                best = best.max(b >> 20);
            }
        }
    }
    if best == 0 {
        let out = std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"]).output().ok()?;
        best = String::from_utf8_lossy(&out.stdout).lines().filter_map(|l| l.trim().parse::<u64>().ok()).max().unwrap_or(0);
    }
    (best > 0).then_some(best as u32)
}

/// Default tile pool: 58 % of the card (14 GB on a 24 GB card), the rest for
/// display, Glow, other software.
pub fn default_vram_mb() -> u32 {
    gpu_vram_mb().map(|v| (v * 58 / 100 / 500 * 500).clamp(1500, 14000)).unwrap_or(4000)
}

/// Setting ceiling: 75 % of the card.
pub fn max_vram_mb() -> u32 {
    gpu_vram_mb().map(|v| (v * 3 / 4).max(1500)).unwrap_or(20000)
}

/// Default sequence memory: 55 % of the machine's RAM (at least 8 GB). With
/// proxies, 100 GB hold 150 UHD frames of 22 layers: the whole loop at 25 fps.
pub fn default_ram_gb() -> u32 {
    (total_ram_gb() * 55 / 100).max(8)
}

/// Total RAM of the machine (GB), to bound the settings.
pub fn total_ram_gb() -> u32 {
    adam_core::platform::total_ram().map(|b| (b >> 30) as u32).unwrap_or(64)
}

/// Free space on the disk containing `dir` (GB).
pub fn free_disk_gb(dir: &str) -> Option<u32> {
    adam_core::platform::free_disk(std::path::Path::new(dir)).map(|b| (b >> 30) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unreadable_preferences_are_kept_aside() {
        let dir = std::env::temp_dir().join(format!("adam_prefs_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("preferences.ron");
        std::fs::write(&p, "(node_keys: {\"Merge\": ").unwrap();
        let (_, trouble) = read_or_set_aside(&p);
        assert!(!p.exists());
        assert_eq!(std::fs::read_to_string(dir.join("preferences.bad.ron")).unwrap(), "(node_keys: {\"Merge\": ");
        // the window is told where the copy is
        assert_eq!(trouble, Some(Trouble::SetAside(dir.join("preferences.bad.ron"))));
        assert!(notice_text(&trouble.unwrap()).contains("preferences.bad.ron"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn only_a_missing_file_means_no_preferences_yet() {
        let dir = std::env::temp_dir().join(format!("adam_prefs_read_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // no file: the defaults, nothing to say, saving allowed
        assert_eq!(read_or_set_aside(&dir.join("preferences.ron")).1, None);
        // something there that cannot be read as a file (here a folder of that name): the defaults,
        // left where it is, and the session told not to save over it
        let p = dir.join("held.ron");
        std::fs::create_dir_all(&p).unwrap();
        let (_, trouble) = read_or_set_aside(&p);
        assert!(matches!(trouble, Some(Trouble::NotRead(_))), "{trouble:?}");
        assert!(p.exists() && !dir.join("held.bad.ron").exists());
        // bytes that are not text: damaged, kept aside like a file cut short
        let p = dir.join("bytes.ron");
        std::fs::write(&p, [0xFFu8, 0xFE, 0x00, 0x28]).unwrap();
        assert_eq!(read_or_set_aside(&p).1, Some(Trouble::SetAside(dir.join("bytes.bad.ron"))));
        assert!(!p.exists());
        // a good file: read, nothing to say
        let p = dir.join("good.ron");
        std::fs::write(&p, ron::to_string(&Prefs::default()).unwrap()).unwrap();
        assert_eq!(read_or_set_aside(&p).1, None);
        assert!(p.exists());
        // the temporary file of a save carries the process id
        assert!(temp_path(&p).to_string_lossy().ends_with(&format!("good.ron.tmp-{}", std::process::id())));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A settings file is written beside itself then renamed over it: whole or not at all, and
    /// no temporary file left behind; its folder is made when missing.
    #[test]
    fn settings_files_are_replaced_whole() {
        let dir = std::env::temp_dir().join(format!("adam_atomic_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let p = dir.join("sub").join("viewer_bg.txt");
        write_atomic(&p, "3").unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "3");
        write_atomic(&p, "12").unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "12");
        let left: Vec<_> = std::fs::read_dir(p.parent().unwrap()).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(left, vec![std::ffi::OsString::from("viewer_bg.txt")]);
        // a place that cannot be written: an error, and nothing left behind
        let blocked = dir.join("blocked.ron");
        std::fs::create_dir_all(blocked.join("inside")).unwrap();
        assert!(write_atomic(&blocked, "x").is_err());
        assert!(!temp_path(&blocked).exists());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Any RON settings file is read like the preferences: a damaged one is set aside as
    /// `<name>.bad.ron`, not read as empty (the next save wrote the empty list over it).
    #[test]
    fn unreadable_ron_settings_are_kept_aside() {
        let dir = std::env::temp_dir().join(format!("adam_ron_aside_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("workspaces.ron");
        std::fs::write(&p, "[(name: \"Mine\", dock: ").unwrap();
        let (v, trouble) = read_ron_or_set_aside::<Vec<String>>(&p);
        assert!(v.is_empty());
        assert_eq!(trouble, Some(Trouble::SetAside(dir.join("workspaces.bad.ron"))));
        assert!(!p.exists() && dir.join("workspaces.bad.ron").exists());
        std::fs::write(&p, "[\"a\", \"b\"]").unwrap();
        assert_eq!(read_ron_or_set_aside::<Vec<String>>(&p), (vec!["a".to_string(), "b".to_string()], None));
        assert_eq!(read_ron_or_set_aside::<Vec<String>>(&dir.join("none.ron")), (Vec::new(), None));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn unreadable_json_settings_are_kept_aside() {
        let dir = std::env::temp_dir().join(format!("adam_json_settings_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // the assistant's settings with its key, and a provider's setting of another type (another version)
        let p = dir.join("assistant.json");
        let text = r#"{"provider": "anthropic", "api_key": "test-key", "live": "yes"}"#;
        std::fs::write(&p, text).unwrap();
        let (got, held) = read_json_or_set_aside::<crate::assistant::AssistantPrefs>(&p);
        assert_eq!((got, held), (crate::assistant::AssistantPrefs::default(), false));
        assert!(!p.exists());
        assert_eq!(std::fs::read_to_string(dir.join("assistant.bad.json")).unwrap(), text);
        // cut short
        let p = dir.join("cut.json");
        std::fs::write(&p, r#"{"provider": "anthropic", "api_k"#).unwrap();
        assert!(!read_json_or_set_aside::<crate::assistant::AssistantPrefs>(&p).1);
        assert!(!p.exists() && dir.join("cut.bad.json").exists());
        // no file: the defaults, saving allowed
        assert_eq!(read_json_or_set_aside::<crate::assistant::AssistantPrefs>(&p), (crate::assistant::AssistantPrefs::default(), false));
        // something there that cannot be read as a file (a folder of that name): left, nothing saved over it
        let held = dir.join("held.json");
        std::fs::create_dir_all(&held).unwrap();
        assert!(read_json_or_set_aside::<crate::assistant::AssistantPrefs>(&held).1);
        assert!(held.exists() && !dir.join("held.bad.json").exists());
        // a good file, missing settings included: read, kept
        let p = dir.join("good.json");
        std::fs::write(&p, r#"{"provider": "anthropic", "api_key": "test-key"}"#).unwrap();
        let (got, held) = read_json_or_set_aside::<crate::assistant::AssistantPrefs>(&p);
        assert!(!held && got.api_key == "test-key" && got.provider == "anthropic" && got.model == "opus");
        assert!(p.exists());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The old defaults are replaced once, in a file written before that change; a value the user
    /// then picks that happens to equal an old default (48 GB of RAM cache, a snapping of 12, a
    /// timeline 158 points high) stays at the next start, and the one after.
    #[test]
    fn old_defaults_are_replaced_once() {
        let old: Prefs = ron::from_str("(ram_cache_gb: 48, vram_mb: 8000, timeline_h: 158.0, graph: (snap_strength: 12.0))").unwrap();
        let p = Prefs::migrated(old);
        assert_eq!((p.ram_cache_gb, p.timeline_h, p.graph.snap_strength), (default_ram_gb(), 40.0, 5.0));
        assert_eq!(p.vram_mb, default_vram_mb().min(max_vram_mb()));
        // the user's own choices, saved since: kept, start after start
        let mut mine = p;
        (mine.ram_cache_gb, mine.vram_mb, mine.timeline_h, mine.graph.snap_strength) = (48, 8000.min(max_vram_mb()), 158.0, 12.0);
        let mut back: Prefs = ron::from_str(&ron::to_string(&mine).unwrap()).unwrap();
        for _ in 0..2 {
            back = Prefs::migrated(back);
            assert_eq!((back.ram_cache_gb, back.vram_mb, back.timeline_h, back.graph.snap_strength), (48, 8000.min(max_vram_mb()), 158.0, 12.0));
        }
        // new preferences need none of it
        let mut fresh = Prefs::default();
        fresh.vram_mb = fresh.vram_mb.min(max_vram_mb());
        assert!(Prefs::migrated(fresh.clone()) == fresh);
    }

    #[test]
    fn preferences_without_shortcut_keys_load() {
        // a file of the builds before the shortcut table: its node keys kept, every action on its default
        let p: Prefs = ron::from_str("(node_keys: {\"Blur\": \"Shift+K\"}, node_keys_v: 1, language: \"fr\")").unwrap();
        assert_eq!(p.node_keys.get("Blur").map(String::as_str), Some("Shift+K"));
        assert!(p.shortcut_keys.is_empty());
        assert_eq!(p.shortcut_keys_v, 0);
        assert_eq!(crate::shortcuts::Keymap::from_map(&p.shortcut_keys), crate::shortcuts::Keymap::DEFAULT);
        // the user's keys are written and read back
        let mut p = Prefs::default();
        p.shortcut_keys.insert("frame_nodes".into(), "Shift+G".into());
        let back: Prefs = ron::from_str(&ron::to_string(&p).unwrap()).unwrap();
        assert_eq!(back.shortcut_keys, p.shortcut_keys);
        assert_eq!(back.shortcut_keys_v, 1);
    }

    #[test]
    fn no_accent_picked_opens_on_teal_and_a_pick_stays() {
        // a file of the betas (amber the default then, saved as None): the application's own, teal
        let p: Prefs = ron::from_str("(ui: (accent: None))").unwrap();
        assert_eq!(crate::gear_theme::resolve(&p.ui, crate::theme::GEAR_COMP_ACCENT).pal.accent, crate::gear_theme::resolve(&Prefs::default().ui, crate::theme::GEAR_COMP_ACCENT).pal.accent);
        assert_eq!(p.ui.accent, None);
        // a colour picked, the default's too, is saved as itself and read back as it
        for c in [crate::theme::GEAR_COMP_ACCENT, crate::theme::AMBER] {
            let mut p = Prefs::default();
            p.ui.accent = Some(c);
            let back: Prefs = ron::from_str(&ron::to_string(&p).unwrap()).unwrap();
            assert_eq!(back.ui.accent, Some(c));
        }
    }
}
